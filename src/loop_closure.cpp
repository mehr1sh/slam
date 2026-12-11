#include "scratch/loop_closure.hpp"

#include <algorithm>
#include <set>
#include <unordered_set>
#include <utility>
#include <vector>

namespace scratch {
namespace {

struct CandidateResult {
    std::shared_ptr<Frame> frame;
    std::vector<Match> matches;
    std::vector<Match> pnpMatches;
    std::vector<int> inliers;
    Pose correctedPose;
};

bool fuseLandmarks(Map& map, LandmarkId keepId, LandmarkId removeId) {
    if (keepId == removeId) return false;
    auto* keep = map.landmark(keepId);
    auto* remove = map.landmark(removeId);
    if (!keep || !remove || !keep->active || !remove->active) return false;

    const auto observations = remove->observations;
    for (const auto& [frameId, featureIndex] : observations) {
        auto frame = map.frame(frameId);
        if (!frame || featureIndex >= frame->landmarkIds.size()) continue;
        const auto existing = keep->observations.find(frameId);
        if (existing != keep->observations.end()) {
            // A landmark stores at most one observation per frame. Keep the old
            // loop-side measurement and detach the duplicate feature.
            frame->landmarkIds[featureIndex] = -1;
            continue;
        }
        frame->landmarkIds[featureIndex] = -1;
        map.addObservation(keepId, frame, featureIndex);
    }
    map.landmarks().erase(removeId);
    return true;
}

}  // namespace

LoopClosureReport LoopClosure::detectAndCorrect(
    Map& map, const std::shared_ptr<Frame>& current) const {
    LoopClosureReport report;
    if (!current || !current->hasPose || !current->keyframe) return report;
    const auto& keyframes = map.keyframes();
    if (keyframes.size() < options_.minimumKeyframes ||
        current->id < options_.minimumFrameSeparation)
        return report;

    CandidateResult best;
    for (FrameId frameId : keyframes) {
        if (frameId == current->id ||
            frameId + options_.minimumFrameSeparation > current->id)
            continue;
        auto candidate = map.frame(frameId);
        if (!candidate || !candidate->hasPose) continue;
        ++report.candidatesTested;

        auto matches = matcher_.match(candidate->features, current->features);
        if (matches.size() < options_.minimumDescriptorMatches) continue;

        std::vector<Vec3> world;
        std::vector<Vec2> pixels;
        std::vector<Match> pnpMatches;
        std::unordered_set<LandmarkId> usedLandmarks;
        std::unordered_set<int> usedCurrentFeatures;
        for (const auto& match : matches) {
            if (match.query < 0 || match.train < 0 ||
                static_cast<std::size_t>(match.query) >= candidate->landmarkIds.size() ||
                static_cast<std::size_t>(match.train) >= current->features.size())
                continue;
            const auto signedId = candidate->landmarkIds[static_cast<std::size_t>(match.query)];
            if (signedId < 0) continue;
            const auto landmarkId = static_cast<LandmarkId>(signedId);
            const auto* landmark = map.landmark(landmarkId);
            if (!landmark || !landmark->active ||
                !usedLandmarks.insert(landmarkId).second ||
                !usedCurrentFeatures.insert(match.train).second)
                continue;
            world.push_back(landmark->position);
            pixels.push_back(current->features[static_cast<std::size_t>(match.train)].pixel);
            pnpMatches.push_back(match);
        }
        if (world.size() < options_.minimumPnpCorrespondences) continue;

        std::vector<int> inliers;
        const auto pose = geometry_.pnpRansac(world, pixels, &inliers);
        if (!pose || inliers.size() < options_.minimumPnpInliers ||
            static_cast<double>(inliers.size()) <
                options_.minimumPnpInlierRatio * static_cast<double>(world.size()))
            continue;

        if (!best.frame || inliers.size() > best.inliers.size() ||
            (inliers.size() == best.inliers.size() && matches.size() > best.matches.size())) {
            best = {std::move(candidate), std::move(matches), std::move(pnpMatches),
                    std::move(inliers), *pose};
        }
    }
    if (!best.frame) return report;

    report.candidateFrame = best.frame->id;
    report.descriptorMatches = best.matches.size();
    report.pnpCorrespondences = best.pnpMatches.size();
    report.pnpInliers = best.inliers.size();

    // Where both sides already own landmarks, the two local map regions provide
    // 3D-3D pairs.  Estimate current-region -> historical-region Sim(3) to remove
    // monocular scale drift before fusing the duplicate landmarks.
    std::vector<Vec3> currentPoints, historicalPoints;
    std::set<std::pair<LandmarkId, LandmarkId>> uniquePairs;
    for (int inlier : best.inliers) {
        if (inlier < 0 || static_cast<std::size_t>(inlier) >= best.pnpMatches.size()) continue;
        const auto& match = best.pnpMatches[static_cast<std::size_t>(inlier)];
        const auto historicalSigned = best.frame->landmarkIds[static_cast<std::size_t>(match.query)];
        const auto currentSigned = current->landmarkIds[static_cast<std::size_t>(match.train)];
        if (historicalSigned < 0) continue;
        const auto historicalId = static_cast<LandmarkId>(historicalSigned);
        if (currentSigned < 0) continue;
        const auto currentId = static_cast<LandmarkId>(currentSigned);
        if (currentId == historicalId) continue;
        if (!uniquePairs.insert({historicalId, currentId}).second) continue;
        const auto* historicalLandmark = map.landmark(historicalId);
        const auto* currentLandmark = map.landmark(currentId);
        if (!historicalLandmark || !currentLandmark ||
            !historicalLandmark->active || !currentLandmark->active)
            continue;
        historicalPoints.push_back(historicalLandmark->position);
        currentPoints.push_back(currentLandmark->position);
    }
    report.sim3Correspondences = currentPoints.size();

    if (currentPoints.size() >= options_.minimumSim3Correspondences) {
        std::vector<int> sim3Inliers;
        const auto correction = estimateSim3Ransac(currentPoints, historicalPoints,
                                                    &sim3Inliers);
        if (correction && sim3Inliers.size() >= options_.minimumSim3Inliers &&
            correction->scale >= options_.minimumSim3Scale &&
            correction->scale <= options_.maximumSim3Scale) {
            report.usedSim3 = true;
            report.sim3Scale = correction->scale;
            report.sim3Inliers = sim3Inliers.size();
            poseGraphOptimizer_.optimizeLoop(map, best.frame->id, current->id, *correction);
        }
    }

    // PnP is the final geometric loop constraint in the historical map frame.
    current->pose = best.correctedPose;

    // Turn the verified loop into persistent graph connectivity.  Unassociated
    // current features observe the historical landmark; duplicate landmarks are
    // merged so subsequent BA sees measurements from both sides of the loop.
    for (int inlier : best.inliers) {
        if (inlier < 0 || static_cast<std::size_t>(inlier) >= best.pnpMatches.size()) continue;
        const auto& match = best.pnpMatches[static_cast<std::size_t>(inlier)];
        const auto historicalSigned = best.frame->landmarkIds[static_cast<std::size_t>(match.query)];
        if (historicalSigned < 0) continue;
        const auto historicalId = static_cast<LandmarkId>(historicalSigned);
        const auto currentSigned = current->landmarkIds[static_cast<std::size_t>(match.train)];
        if (currentSigned < 0) {
            if (map.addObservation(historicalId, current,
                                   static_cast<std::size_t>(match.train)))
                ++report.addedObservations;
        } else {
            const auto currentId = static_cast<LandmarkId>(currentSigned);
            if (currentId != historicalId && fuseLandmarks(map, historicalId, currentId))
                ++report.fusedLandmarks;
        }
    }

    if (options_.globalBundleAdjustmentIterations > 0)
        optimizer_.globalOptimization(map, options_.globalBundleAdjustmentIterations);
    report.accepted = true;
    return report;
}

}  // namespace scratch
