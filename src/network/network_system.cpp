#include "stratum/network/network_system.hpp"

#include "stratum/ecs/components.hpp"
#include "stratum/physics/physics_world.hpp"

#include <algorithm>
#include <cmath>

namespace stratum::network {

NetworkSystem::~NetworkSystem() {
    shutdown();
}

Status NetworkSystem::init_server(std::unique_ptr<ITransport> transport,
                                  const NetworkConfig& cfg) {
    shutdown();
    if (!transport || !transport->is_open()) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Server transport is null or closed"));
    }
    config_ = cfg;
    config_.role = NetworkRole::Server;
    transport_ = std::move(transport);

    ReplicationServer::Config scfg;
    scfg.idle_timeout_sec = cfg.idle_timeout_sec;
    scfg.rtt_resend_sec = cfg.rtt_resend_sec;
    scfg.default_view_radius = cfg.default_view_radius;
    scfg.mtu_bytes = cfg.mtu_bytes;
    server_ = std::make_unique<ReplicationServer>(scfg);
    now_sec_ = 0.0;
    snapshot_accum_ = 0.0;
    return {};
}

Status NetworkSystem::init_client(std::unique_ptr<ITransport> transport,
                                  const NetAddress& server_addr,
                                  const NetworkConfig& cfg) {
    shutdown();
    if (!transport || !transport->is_open()) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Client transport is null or closed"));
    }
    config_ = cfg;
    config_.role = NetworkRole::Client;
    transport_ = std::move(transport);
    client_ = std::make_unique<ReplicationClient>(cfg.jitter_buffer_sec);
    now_sec_ = 0.0;
    snapshot_accum_ = 0.0;

    return client_->connect(server_addr, now_sec_, *transport_, Float3{}, cfg.default_view_radius);
}

void NetworkSystem::shutdown() noexcept {
    if (client_ && transport_ && transport_->is_open() && client_->is_connected()) {
        (void)client_->disconnect(now_sec_, *transport_);
    }
    if (server_) {
        server_->clear();
        server_.reset();
    }
    if (client_) {
        client_->clear();
        client_.reset();
    }
    if (transport_) {
        transport_->close();
        transport_.reset();
    }
    prediction_.reset();
    predicted_entity_ = ecs::Entity::null();
    predicted_net_id_ = 0;
    prediction_step_fn_ = {};
    next_input_seq_ = 1;
    last_reconciled_server_tick_ = 0;
    now_sec_ = 0.0;
    snapshot_accum_ = 0.0;
    config_.role = NetworkRole::None;
}

void NetworkSystem::set_predicted_entity(ecs::Entity entity,
                                         uint32_t net_id,
                                         PredictionController::StepFn step_fn) {
    predicted_entity_ = entity;
    predicted_net_id_ = net_id;
    prediction_step_fn_ = std::move(step_fn);
}

Status NetworkSystem::submit_local_input(ClientInputCmd& cmd, ecs::World& world) {
    if (config_.role != NetworkRole::Client || !client_ || !transport_) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "NetworkSystem not initialized as client"));
    }
    if (cmd.input_seq == 0) {
        cmd.input_seq = next_input_seq_++;
    }
    if (predicted_net_id_ != 0 && world.is_alive(predicted_entity_)) {
        PredictionState cur{};
        if (prediction_.has_history()) {
            cur = prediction_.latest_state();
        } else {
            if (const auto* xf = world.get<ecs::TransformComponent>(predicted_entity_)) {
                cur.position = Vec3(xf->position);
            }
            if (const auto* rb = world.get<ecs::RigidBodyDescComponent>(predicted_entity_)) {
                cur.velocity = Vec3(rb->linear_velocity);
            }
        }
        const PredictionState next = prediction_step_fn_
                                         ? prediction_step_fn_(cur, cmd)
                                         : PredictionController::default_step(cur, cmd);
        prediction_.record_input(cmd.input_seq, cmd, next);

        if (auto* xf = world.get<ecs::TransformComponent>(predicted_entity_)) {
            xf->position = prediction_.smoothed_position().to_float3();
            xf->dirty = true;
        }
        if (auto* rb = world.get<ecs::RigidBodyDescComponent>(predicted_entity_)) {
            rb->linear_velocity = next.velocity.to_float3();
        }
    }
    return client_->send_input(cmd, now_sec_, *transport_);
}

void NetworkSystem::update(ecs::World& world, float dt) {
    update(world, nullptr, dt);
}

void NetworkSystem::update(ecs::World& world, physics::PhysicsWorld* physics, float dt) {
    if (!is_active()) {
        return;
    }
    const double safe_dt = static_cast<double>(std::max(dt, 0.0f));
    now_sec_ += safe_dt;

    if (config_.role == NetworkRole::Server && server_) {
        server_->receive_packets(now_sec_, *transport_);
        const double tick_interval = (config_.tick_rate_hz > 0.0f)
                                         ? (1.0 / static_cast<double>(config_.tick_rate_hz))
                                         : 0.0;
        snapshot_accum_ += safe_dt;
        if (tick_interval <= 0.0 || snapshot_accum_ + 1e-9 >= tick_interval) {
            if (tick_interval > 0.0) {
                snapshot_accum_ = std::fmod(snapshot_accum_, tick_interval);
            }
            server_->send_snapshots(now_sec_, world, *transport_, physics);
        }
        return;
    }

    if (config_.role == NetworkRole::Client && client_) {
        client_->poll(now_sec_, *transport_);
        client_->apply_to_world(now_sec_, world, predicted_net_id_);

        if (predicted_net_id_ != 0 && world.is_alive(predicted_entity_)) {
            const bool had_visual_err = length_sq(prediction_.visual_error_offset()) > 1e-10f;
            prediction_.decay_visual_error(static_cast<float>(safe_dt));

            bool reconciled_mispred = false;
            if (client_->last_server_tick() > last_reconciled_server_tick_) {
                last_reconciled_server_tick_ = client_->last_server_tick();
                if (const NetEntityState* auth = client_->latest_authoritative_state(predicted_net_id_)) {
                    ServerSnapshot snap;
                    snap.ack_input_seq = client_->last_ack_input_seq();
                    snap.auth_position = Vec3(auth->position);
                    snap.auth_velocity = Vec3(auth->velocity);

                    const ReconcileResult rec = prediction_.reconcile(snap, prediction_step_fn_);
                    if (rec.accepted && rec.mispredicted) {
                        reconciled_mispred = true;
                        if (auto* rb = world.get<ecs::RigidBodyDescComponent>(predicted_entity_)) {
                            rb->linear_velocity = rec.final_state.velocity.to_float3();
                        }
                    }
                }
            }

            if (reconciled_mispred || had_visual_err) {
                if (auto* xf = world.get<ecs::TransformComponent>(predicted_entity_)) {
                    xf->position = prediction_.smoothed_position().to_float3();
                    xf->dirty = true;
                }
            }
        }
    }
}

bool NetworkSystem::is_connected() const noexcept {
    if (config_.role == NetworkRole::Client && client_) {
        return client_->is_connected();
    }
    return false;
}

uint32_t NetworkSystem::client_id() const noexcept {
    if (config_.role == NetworkRole::Client && client_) {
        return client_->client_id();
    }
    return 0;
}

} // namespace stratum::network
