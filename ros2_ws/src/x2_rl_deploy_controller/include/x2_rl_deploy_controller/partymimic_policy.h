#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <stdexcept>
#include <utility>

#include "x2_rl_deploy_controller/predictor/interface/i_predictor.h"

// Maintains the 50 Hz policy history shared by the ROS2 node and local Sim2Sim.
class PartyMimicPolicy
{
 public:
  static int InputWidth(int joints, int history) { return (3 * joints + 8) * history; }

  PartyMimicPolicy(rl::predictor::IPredictor &predictor, int history, int frames,
                   Eigen::VectorXf default_pose, Eigen::VectorXf scale)
      : predictor_(predictor), joints_(default_pose.size()), history_(history), frames_(frames),
        default_pose_(std::move(default_pose)), scale_(std::move(scale)),
        obs_(InputWidth(joints_, history_)), action_(Eigen::VectorXf::Zero(joints_))
  {
    if (joints_ <= 0 || history_ <= 0 || frames_ <= 0 || scale_.size() != joints_ ||
        !default_pose_.allFinite() || !scale_.allFinite() || (scale_.array() <= 0.0f).any()) {
      throw std::invalid_argument("Invalid PartyMimic policy configuration");
    }
  }

  void Reset()
  {
    frame_ = 0;
    action_.setZero();
  }

  bool Finished() const { return frame_ == frames_; }
  const Eigen::VectorXf &Action() const { return action_; }
  const Eigen::VectorXf &Observation() const { return obs_; }

  Eigen::VectorXf Step(const Eigen::VectorXf &q, const Eigen::VectorXf &qd,
                       const Eigen::Vector3f &gyro, const Eigen::Quaternionf &imu)
  {
    if (Finished() || q.size() != joints_ || qd.size() != joints_ || !q.allFinite() ||
        !qd.allFinite() || !gyro.allFinite() || !imu.coeffs().allFinite() || imu.squaredNorm() < 1.e-6f) {
      throw std::runtime_error("Invalid PartyMimic state or reference frame");
    }

    const int width = InputWidth(joints_, 1);
    Eigen::VectorXf row(width);
    row << q, qd, gyro, imu.w(), imu.x(), imu.y(), imu.z(), action_, static_cast<float>(frame_);
    if (frame_ == 0) {
      for (int i = 0; i < history_; ++i) obs_.segment(i * width, width) = row;
    } else {
      const int past = obs_.size() - width;
      obs_.head(past) = obs_.tail(past).eval();
      obs_.tail(width) = row;
    }

    const Eigen::VectorXf action = predictor_.Predict(obs_);
    if (action.size() != joints_ || !action.allFinite()) {
      throw std::runtime_error("Unexpected PartyMimic ONNX output");
    }
    action_ = action;
    ++frame_;
    return default_pose_ + scale_.cwiseProduct(action_);
  }

 private:
  rl::predictor::IPredictor &predictor_;
  int joints_;
  int history_;
  int frames_;
  Eigen::VectorXf default_pose_;
  Eigen::VectorXf scale_;
  Eigen::VectorXf obs_;
  Eigen::VectorXf action_;
  int frame_{0};
};
