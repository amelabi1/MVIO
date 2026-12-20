#pragma once
#include <string>
struct MonocularTrackerConfig {
    int max_features = 100;
    int feature_spacing = 25;
    int fast_threshold = 15;
    std::string feature_detector = "fast";
    double shi_tomasi_quality = 0.01;
    double low_feature_shi_tomasi_quality = 0.005;
    double pixel_distance_threshold = 40.0;
    int win_size = 21;
    int max_iteration = 30;
    double track_precision = 0.01;
    bool use_imu_prediction_for_klt = true;
    double temporal_fb_threshold = 0.8;
    bool use_feature_quality_gate = false;
    double minimum_fast_response = 20.0;
    double observer_fb_threshold = 0.02;
    double feature_quality_retention = 0.90;
    double feature_quality_min_median_response = 50.0;
    bool use_low_feature_mode = false;
    int low_feature_enter_active_count = 3;
    int low_feature_target_total_features = 80;
    int normal_target_total_features = 50;
    int low_feature_mode_feature_spacing = 18;
    double low_feature_mode_pixel_distance_threshold = 15.0;
};
