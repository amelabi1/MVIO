#include "MonocularTracker.h"
#include <iostream>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <Eigen/Dense>
#include <opencv2/core/eigen.hpp>
#include <opencv2/opencv.hpp>
using namespace cv;
using namespace Eigen;
using namespace std;
MonocularTracker::MonocularTracker() {
    next_feature_id_ = 0;
    current_klt_win_size_ = config_.win_size;
}
bool MonocularTracker::loadConfig(const std::string& config_file_path) {
    std::ifstream test_file(config_file_path);
    if (!test_file.good()) {
        std::cerr << "[MonocularTracker] Error: Config file not found or not readable: " << config_file_path << std::endl;
        return false;
    }
    test_file.close();
    cv::FileStorage fs(config_file_path, cv::FileStorage::READ);
    if (!fs.isOpened()) {
        std::cerr << "[MonocularTracker] Error:  Could not parse config file (invalid YAML)." << std::endl;
        return false;
    }
    if (!fs["max_features"].empty()) fs["max_features"] >> config_.max_features;
    if (config_.max_features < 1) {
        std::cerr << "[MonocularTracker] Error: max_features must be positive." << std::endl;
        return false;
    }
    if (!fs["feature_spacing"].empty()) fs["feature_spacing"] >> config_.feature_spacing;
    if (!fs["fast_threshold"].empty()) fs["fast_threshold"] >> config_.fast_threshold;
    if (!fs["feature_detector"].empty()) {
        fs["feature_detector"] >> config_.feature_detector;
        std::transform(config_.feature_detector.begin(), config_.feature_detector.end(), config_.feature_detector.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); }); }
    if (!fs["shi_tomasi_quality"].empty()) fs["shi_tomasi_quality"] >> config_.shi_tomasi_quality;
    if (!fs["low_feature_shi_tomasi_quality"].empty()) {
        fs["low_feature_shi_tomasi_quality"] >> config_.low_feature_shi_tomasi_quality; }
    if (!fs["pixel_distance_threshold"].empty()) fs["pixel_distance_threshold"] >> config_.pixel_distance_threshold;
    if (!fs["win_size"].empty()) fs["win_size"] >> config_.win_size;
    if (!fs["max_iteration"].empty()) fs["max_iteration"] >> config_.max_iteration;
    if (!fs["track_precision"].empty()) fs["track_precision"] >> config_.track_precision;
    if (!fs["use_imu_prediction_for_klt"].empty()) {int enabled = 1; fs["use_imu_prediction_for_klt"] >> enabled;
        config_.use_imu_prediction_for_klt = enabled != 0;}
    if (!fs["temporal_fb_threshold"].empty()) { fs["temporal_fb_threshold"] >> config_.temporal_fb_threshold; }
    config_.temporal_fb_threshold = std::max(0.0, config_.temporal_fb_threshold);
    if (!fs["use_feature_quality_gate"].empty()) {
        int enabled = 0;
        fs["use_feature_quality_gate"] >> enabled;
        config_.use_feature_quality_gate = enabled != 0;}
    if (!fs["minimum_fast_response"].empty()) {
        fs["minimum_fast_response"] >> config_.minimum_fast_response;}
    if (!fs["observer_fb_threshold"].empty()) {
        fs["observer_fb_threshold"] >> config_.observer_fb_threshold;}
    if (!fs["feature_quality_retention"].empty()) {
        fs["feature_quality_retention"] >> config_.feature_quality_retention;}
    if (!fs["feature_quality_min_median_response"].empty()) {
        fs["feature_quality_min_median_response"] >>
            config_.feature_quality_min_median_response;}
    if (!fs["use_low_feature_mode"].empty()) {
        int use_low_feature_mode_flag = 0;
        fs["use_low_feature_mode"] >> use_low_feature_mode_flag;
        config_.use_low_feature_mode = (use_low_feature_mode_flag != 0);
    }
    if (!fs["low_feature_enter_active_count"].empty()) {
        fs["low_feature_enter_active_count"] >> config_.low_feature_enter_active_count;
    }
    if (!fs["low_feature_target_total_features"].empty()) {
        fs["low_feature_target_total_features"] >> config_.low_feature_target_total_features;
    }
    if (!fs["normal_target_total_features"].empty()) {
        fs["normal_target_total_features"] >> config_.normal_target_total_features;
    }
    if (!fs["low_feature_mode_feature_spacing"].empty()) {
        fs["low_feature_mode_feature_spacing"] >> config_.low_feature_mode_feature_spacing;
    }
    if (!fs["low_feature_mode_pixel_distance_threshold"].empty()) {
        fs["low_feature_mode_pixel_distance_threshold"] >> config_.low_feature_mode_pixel_distance_threshold;
    }
    current_klt_win_size_ = config_.win_size;
    return true; }
void MonocularTracker::setCameraParams(const cv::Mat& K_l, const cv::Mat& D_l, const Eigen::Matrix4d& T_body_left, const cv::Size& img_size) {
    cv::Mat K_l_copy, D_l_copy;
    K_l.copyTo(K_l_copy); D_l.copyTo(D_l_copy);
    T_body_left_ = T_body_left;
    cv::Mat R = cv::Mat::eye(3, 3, CV_64F);
    cv::Mat P;
    K_l_copy.copyTo(P);
    R_rect_to_physical_ = Eigen::Matrix3d::Identity();
    cv::initUndistortRectifyMap(K_l_copy, D_l_copy, R, P, img_size, CV_16SC2, map_l1_, map_l2_);
    cv::cv2eigen(P, P_l_K_);
    P_l_K_inv_ = P_l_K_.inverse();
}
TrackerOutput MonocularTracker::processMonocular(const cv::Mat& img_left, double timestamp) {
    cv::Mat img_left_rect;
    if (map_l1_.empty() || map_l2_.empty()) {
        std::cerr << "[MonocularTracker] Error: Camera parameters not set" << std::endl; return TrackerOutput{{}};}
    cv::remap(img_left, img_left_rect, map_l1_, map_l2_, cv::INTER_LINEAR);
    prev_left_ = cur_left_.clone();
    cur_left_ = img_left_rect.clone();
    int temporal_klt_win_size = std::max(3, config_.win_size);
    if (prev_left_.empty()) { detectNewFeatures(); updateMonocularBearings();
        for (auto& kv : features_) {
            if (kv.second.has_bearing) {
                kv.second.status = Feature::ACTIVE;
            } }
        prev_frame_timestamp_ = timestamp;
        return TrackerOutput{collectActiveLandmarks()};
    }
    integrateGyroBuffer(imu_buffer_, prev_frame_timestamp_, timestamp);
    current_klt_win_size_ = temporal_klt_win_size;
    trackFeaturesTemporal();
    updateMonocularBearings();
    int active_count_after_prune = 0;
    for (const auto& [id, feat] : features_) {
        if (feat.status == Feature::ACTIVE && feat.has_bearing) {
            ++active_count_after_prune;}}
    low_feature_mode_active_ = false;
    if (config_.use_low_feature_mode) {
        low_feature_mode_active_ = active_count_after_prune < std::max(1, config_.low_feature_enter_active_count);}
    activateCandidatesWithBearings();
    manageActiveSetSelective();
    if (low_feature_mode_active_) {
        const int low_feature_target = std::min(
            config_.max_features, config_.low_feature_target_total_features);
        if (static_cast<int>(features_.size()) < low_feature_target) {
            detectNewFeatures(low_feature_target - static_cast<int>(features_.size()));
        }
        updateMonocularBearings();
        activateCandidatesWithBearings();
    }
    removeLandmarksTooClose();
    prev_frame_timestamp_ = timestamp;
    return TrackerOutput{collectActiveLandmarks()};
}
void MonocularTracker::detectNewFeatures(int max_to_add) {
    if (max_to_add <= 0) max_to_add = config_.max_features;
    const int remaining_capacity = std::max(
        0, config_.max_features - static_cast<int>(features_.size()));
    max_to_add = std::min(max_to_add, remaining_capacity);
    if (max_to_add == 0) return;
    const int feature_spacing = low_feature_mode_active_
        ? std::max(1, config_.low_feature_mode_feature_spacing)
        : std::max(1, config_.feature_spacing);
    cv::Mat mask(cur_left_.size(), CV_8UC1, cv::Scalar(255));
    for (const auto& kv : features_) {
        if (kv.second.status == Feature::ACTIVE) {
            cv::circle(mask, kv.second.px_left, feature_spacing, cv::Scalar(0), -1);
        } }
    std::vector<cv::Point2f> candidate_points;
    std::vector<float> candidate_responses;
    if (config_.feature_detector == "shi_tomasi") {const double quality = low_feature_mode_active_ ? std::max(1e-6, config_.low_feature_shi_tomasi_quality) : std::max(1e-6, config_.shi_tomasi_quality);
        cv::goodFeaturesToTrack(cur_left_, candidate_points, max_to_add, quality, static_cast<double>(feature_spacing), mask);
        candidate_responses.assign(candidate_points.size(), 0.0f);
    } else {
        std::vector<cv::KeyPoint> new_kps;
        const int fast_threshold = config_.fast_threshold;
        cv::FAST(cur_left_, new_kps, fast_threshold, true);
        std::sort(new_kps.begin(), new_kps.end(), [](const cv::KeyPoint& a, const cv::KeyPoint& b) {
            return a.response > b.response;
        });
        const float min_response_threshold = static_cast<float>(fast_threshold);
        candidate_points.reserve(new_kps.size());
        for (const auto& kp : new_kps) {
            if (kp.response >= min_response_threshold) {
                candidate_points.push_back(kp.pt);
                candidate_responses.push_back(kp.response);}
        } }
    int added = 0;
    for (std::size_t candidate_index = 0; candidate_index < candidate_points.size(); ++candidate_index) {
        const cv::Point2f& pt = candidate_points[candidate_index];
        if (added >= max_to_add) break;
        const cv::Point kp_i(cvRound(pt.x), cvRound(pt.y));
        if (kp_i.x < 0 || kp_i.y < 0 || kp_i.x >= cur_left_.cols || kp_i.y >= cur_left_.rows) continue;
        if (mask.at<uchar>(kp_i) == 0) continue;
        Feature f;
        f.id = next_feature_id_++;
        f.px_left = pt;
        f.bearing_C_rect = Eigen::Vector3d::Zero();
        f.lifetime = 1;
        f.status = Feature::CANDIDATE;
        f.has_bearing = false;
        f.detector_response = candidate_responses[candidate_index];
        features_[f.id] = f;
        cv::circle(mask, pt, feature_spacing, cv::Scalar(0), -1);
        added++;
    }}
void MonocularTracker::removeLandmarksTooClose() {
    if (features_.empty()) return;
    std::vector<int> active_ids;
    active_ids.reserve(features_.size());
    for (const auto& kv : features_) {
        if (kv.second.status == Feature::ACTIVE) {active_ids.push_back(kv.first);}
    }
    if (active_ids.size() < 2) return;
    std::sort(active_ids.begin(), active_ids.end(),
              [&](int a, int b) {
                  const Feature& fa = features_.at(a);
                  const Feature& fb = features_.at(b);
                  if (fa.lifetime != fb.lifetime) return fa.lifetime > fb.lifetime;
                  return a < b;});
    const double min_dist = low_feature_mode_active_
        ? std::max(1.0, config_.low_feature_mode_pixel_distance_threshold)
        : std::max(1.0, static_cast<double>(config_.pixel_distance_threshold));
    const double min_dist2 = min_dist * min_dist;
    std::vector<int> kept;
    kept.reserve(active_ids.size());
    std::vector<int> removed;
    for (int id : active_ids) {
        const cv::Point2f p = features_.at(id).px_left;
        bool too_close = false;
        for (int kid : kept) {
            const cv::Point2f q = features_.at(kid).px_left;
            const double dx = static_cast<double>(p.x - q.x);
            const double dy = static_cast<double>(p.y - q.y);
            if ((dx * dx + dy * dy) < min_dist2) {
                too_close = true;
                break;
            }
        }
        if (too_close) {  removed.push_back(id);   } else { kept.push_back(id); }
    }
    for (int id : removed) { features_.erase(id);}
}
std::vector<TrackedLandmark> MonocularTracker::collectActiveLandmarks() const {
    struct QualityCandidate {
        TrackedLandmark landmark;
        bool proposed_rejection;
        double severity;
    };
    std::vector<QualityCandidate> candidates;
    candidates.reserve(features_.size());
    std::vector<float> active_responses;
    active_responses.reserve(features_.size());
    for (const auto& [id, feat] : features_) {
        if (feat.status == Feature::ACTIVE && feat.has_bearing) {
            active_responses.push_back(feat.detector_response);}}
    double median_response = 0.0;
    if (!active_responses.empty()) {
        auto middle = active_responses.begin() + active_responses.size() / 2;
        std::nth_element(active_responses.begin(), middle, active_responses.end());
        median_response = *middle;}
    for (const auto& [id, feat] : features_) {
        if (feat.status != Feature::ACTIVE) continue;
        if (!feat.has_bearing) continue;
        bool proposed_rejection = false;
        double severity = 0.0;
        if (config_.use_feature_quality_gate) {
            if (config_.feature_detector == "fast" &&
                feat.detector_response < config_.minimum_fast_response) {
                proposed_rejection = true;
                severity = std::max(severity,
                    (config_.minimum_fast_response - feat.detector_response) /
                    std::max(1.0, config_.minimum_fast_response));}
            if (!prev_left_.empty() &&
                (!feat.has_fb_error || feat.last_fb_error > config_.observer_fb_threshold)) {
                proposed_rejection = true;
                severity = std::max(severity, feat.has_fb_error
                    ? feat.last_fb_error / std::max(1e-12, config_.observer_fb_threshold) - 1.0
                    : 1.0);}
        }
        candidates.push_back({TrackedLandmark{id, feat.px_left, feat.bearing_C_rect},
                              proposed_rejection, severity});}
    std::vector<bool> reject(candidates.size(), false);
    if (config_.use_feature_quality_gate &&
        median_response >= config_.feature_quality_min_median_response) {
        std::vector<std::size_t> proposed;
        proposed.reserve(candidates.size());
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            if (candidates[i].proposed_rejection) proposed.push_back(i);}
        std::sort(proposed.begin(), proposed.end(),
            [&](std::size_t a, std::size_t b) {
                if (candidates[a].severity != candidates[b].severity)
                    return candidates[a].severity > candidates[b].severity;
                return candidates[a].landmark.id > candidates[b].landmark.id;});
        const std::size_t maximum_rejections = static_cast<std::size_t>(std::floor(
            (1.0 - config_.feature_quality_retention) * candidates.size()));
        const std::size_t rejection_count = std::min(maximum_rejections, proposed.size());
        for (std::size_t i = 0; i < rejection_count; ++i) reject[proposed[i]] = true;
    }
    std::vector<TrackedLandmark> landmarks;
    landmarks.reserve(candidates.size());
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        if (!reject[i]) landmarks.push_back(candidates[i].landmark);}
    std::sort(landmarks.begin(), landmarks.end(),
              [](const TrackedLandmark& a, const TrackedLandmark& b) {
                  return a.id < b.id;});
    return landmarks;}
void MonocularTracker::trackFeaturesTemporal() {
    if (features_.empty()) return;
    std::vector<cv::Point2f> prev_pts, cur_pts;
    std::vector<int> ids;
    for (auto& kv : features_) {
        prev_pts.push_back(kv.second.px_left);
        ids.push_back(kv.first);
    }
    if (prev_pts.empty()) return;
    std::vector<uchar> status;
    std::vector<float> err;
    cv::TermCriteria criteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, config_.max_iteration, config_.track_precision);
    std::vector<cv::Point2f> pred_pts = config_.use_imu_prediction_for_klt
        ? predictPixelsFromIMU(prev_pts) : prev_pts;
    cur_pts = pred_pts.empty() ? prev_pts : pred_pts;
    cv::calcOpticalFlowPyrLK(prev_left_, cur_left_, prev_pts, cur_pts,
                             status, err, cv::Size(current_klt_win_size_, current_klt_win_size_), 3, criteria,
                             cv::OPTFLOW_USE_INITIAL_FLOW);
    std::vector<cv::Point2f> valid_cur_pts;
    std::vector<cv::Point2f> valid_prev_pts;
    std::vector<size_t> valid_indices;
    for (size_t i = 0; i < status.size(); ++i) {
        if (status[i]) {
            valid_cur_pts.push_back(cur_pts[i]);
            valid_prev_pts.push_back(prev_pts[i]);
            valid_indices.push_back(i);
        }
    }
    std::vector<cv::Point2f> back_pts;
    std::vector<uchar> back_status;
    std::vector<float> back_err;
    if (!valid_cur_pts.empty()) {
        cv::calcOpticalFlowPyrLK(cur_left_, prev_left_, valid_cur_pts, back_pts,
                     back_status, back_err, cv::Size(current_klt_win_size_, current_klt_win_size_), 2, criteria);
    }
    const float fb_threshold = static_cast<float>(config_.temporal_fb_threshold);
    std::vector<int> lost_ids;
    for (size_t i = 0; i < status.size(); ++i) {
        if (status[i]) {
            auto it = std::find(valid_indices.begin(), valid_indices.end(), i);
            if (it != valid_indices.end()) {
                size_t back_idx = std::distance(valid_indices.begin(), it);
                if (back_status[back_idx]) {
                    float fb_error = cv::norm(prev_pts[i] - back_pts[back_idx]);
                    if (fb_error > fb_threshold) {
                        lost_ids.push_back(ids[i]);
                        continue; }
                    features_[ids[i]].last_fb_error = fb_error;
                    features_[ids[i]].has_fb_error = true;
                } else { lost_ids.push_back(ids[i]);
                    continue;
                }
            }
            if (cur_pts[i].x < 0 || cur_pts[i].y < 0 ||
                cur_pts[i].x >= cur_left_.cols || cur_pts[i].y >= cur_left_.rows) {
                lost_ids.push_back(ids[i]);
                continue;
            }
            features_[ids[i]].px_left = cur_pts[i];
            features_[ids[i]].lifetime++;
        } else {
            lost_ids.push_back(ids[i]);
        } }
    for (int id : lost_ids) { features_.erase(id);} }
void MonocularTracker::updateMonocularBearings() {
    if (features_.empty()) return;
    for (auto& kv : features_) {
        const cv::Point2f pl = kv.second.px_left;
        const Eigen::Vector3d pixel(pl.x, pl.y, 1.0);
        Vector3d P_cam_rect = P_l_K_inv_ * pixel;
        P_cam_rect.normalize();
        kv.second.bearing_C_rect = P_cam_rect;
        kv.second.has_bearing = true;
    }}
void MonocularTracker::activateCandidatesWithBearings() {
    if (features_.empty()) return;
    std::vector<int> eligible_candidates;
    for (auto& kv : features_) {
        Feature& feat = kv.second;
        if (feat.status != Feature::CANDIDATE) continue;
        if (!feat.has_bearing) continue;
        eligible_candidates.push_back(kv.first);
    }
    std::sort(eligible_candidates.begin(), eligible_candidates.end());
    for (int id : eligible_candidates) { features_[id].status = Feature::ACTIVE;}
}
void MonocularTracker::integrateGyroBuffer(const std::deque<IMUMeasurement>& imu_buffer,
                                       double t_prev, double t_curr) {
    if (imu_buffer.empty() || t_curr <= t_prev) {
        R_cam_prev_to_cur_rect_ = Eigen::Matrix3d::Identity();
        prev_frame_timestamp_ = t_curr;
        return;
    }
    Eigen::Vector3d integrated_rot_vec = Eigen::Vector3d::Zero();
    double last_time = t_prev;
    bool found_measurement = false;
    for (const auto& meas : imu_buffer) {
        if (meas.timestamp > t_prev && meas.timestamp <= t_curr) {
            double dt = meas.timestamp - last_time;
            if (dt > 0) {
                integrated_rot_vec += meas.gyr * dt;
                last_time = meas.timestamp;
                found_measurement = true;
            }
        }
    }
    if (found_measurement) {
        double remaining_dt = t_curr - last_time;
        if (remaining_dt > 0 && !imu_buffer.empty()) {
            integrated_rot_vec += imu_buffer.back().gyr * remaining_dt;
        }
    }
    cv::Mat rvec = (cv::Mat_<double>(3,1) << integrated_rot_vec(0), integrated_rot_vec(1), integrated_rot_vec(2));
    cv::Mat R_cv;
    cv::Rodrigues(rvec, R_cv);
    Eigen::Matrix3d R_body_motion;
    cv::cv2eigen(R_cv, R_body_motion);
    Eigen::Matrix3d R_camera_to_body = T_body_left_.block<3,3>(0,0);
    Eigen::Matrix3d R_body_to_camera = R_camera_to_body.transpose();
    Eigen::Matrix3d R_cam_prev_to_cur = R_body_to_camera * R_body_motion * R_camera_to_body;
    Eigen::Matrix3d R_rectify = R_rect_to_physical_.transpose();
    R_cam_prev_to_cur_rect_ = R_rectify * R_cam_prev_to_cur * R_rectify.transpose();
    prev_frame_timestamp_ = t_curr;
}
std::vector<cv::Point2f> MonocularTracker::predictPixelsFromIMU(const std::vector<cv::Point2f>& prev_pts) const {
    if (prev_pts.empty()) return {};
    const Eigen::Matrix3d& K = P_l_K_;
    const Eigen::Matrix3d& K_inv = P_l_K_inv_;
    const Eigen::Matrix3d& R = R_cam_prev_to_cur_rect_;
    Eigen::Matrix3d H = K * R * K_inv;
    std::vector<cv::Point2f> pred_pts;
    pred_pts.reserve(prev_pts.size());
    const double eps = 1e-9;
    for (const auto& pt : prev_pts) {
        Eigen::Vector3d p(pt.x, pt.y, 1.0);
        Eigen::Vector3d p_pred = H * p;
        double z = std::abs(p_pred(2)) < eps ? eps : p_pred(2);
        pred_pts.emplace_back(static_cast<float>(p_pred(0) / z),
                              static_cast<float>(p_pred(1) / z));
    }
    return pred_pts;
}
void MonocularTracker::manageActiveSetSelective() {
    const int requested_min_total_features = low_feature_mode_active_
        ? std::max(30, config_.low_feature_target_total_features)
        : 30;
    const int requested_target_total_features = low_feature_mode_active_
        ? std::max(50, config_.low_feature_target_total_features)
        : std::max(1, config_.normal_target_total_features);
    const int min_total_features = std::min(config_.max_features, requested_min_total_features);
    const int target_total_features = std::min(config_.max_features, requested_target_total_features);
    if (static_cast<int>(features_.size()) < min_total_features) {
        detectNewFeatures(target_total_features - static_cast<int>(features_.size()));
    }
}
