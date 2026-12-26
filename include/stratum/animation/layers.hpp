#pragma once

#include "stratum/animation/blend_space.hpp"
#include "stratum/animation/blending.hpp"
#include "stratum/animation/clip.hpp"
#include "stratum/animation/gltf_skin.hpp"
#include "stratum/animation/root_motion.hpp"
#include "stratum/animation/skeleton.hpp"
#include "stratum/animation/state_machine.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace stratum::animation {

enum class AnimLayerSource : uint8_t {
    Clip = 0,
    StateMachine = 1,
    BlendSpace1D = 2,
    BlendSpace2D = 3
};

struct AnimLayer {
    std::string name;
    AnimLayerSource source = AnimLayerSource::Clip;

    // Clip playback parameters (when source == Clip)
    uint32_t clip_index = 0;
    float time_sec = 0.0f;
    float speed = 1.0f;
    bool looping = true;
    bool playing = true;

    // Masking & layer composition
    BoneMask mask = BoneMask::all(1.0f);
    float weight = 1.0f;
    bool additive = false;
    uint32_t additive_ref_clip_index = UINT32_MAX; // UINT32_MAX => skeleton rest pose

    // Source controllers
    AnimationStateMachine state_machine;
    BlendSpace1D blend_space_1d;
    BlendSpace2D blend_space_2d;
    float param_1d = 0.0f;
    Float2 param_2d{0.0f, 0.0f};
    float event_weight_threshold = 0.35f;
};

// Evaluates an ordered AnimLayer stack top-down (layer 0 -> layer N-1) using masked override
// and masked additive blending, morph target weight composition, wrap-safe root motion
// extraction (from layer 0 or any active base layer), and deterministic event collection.
void evaluate_anim_layers(std::span<AnimLayer> layers,
                          float dt,
                          const Skeleton& skel,
                          std::span<const AnimationClip> clips,
                          const MorphTargetData* morph_targets,
                          std::span<PoseTrs> out_pose,
                          std::vector<float>& out_morph_weights,
                          const RootMotionConfig& root_motion_cfg,
                          RootMotionDelta& out_root_motion,
                          std::vector<FiredAnimEvent>* out_events = nullptr,
                          ecs::Entity entity = ecs::Entity::null());

} // namespace stratum::animation
