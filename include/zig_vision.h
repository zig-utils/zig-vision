#ifndef ZIG_VISION_H
#define ZIG_VISION_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum zv_status_t {
  ZV_OK = 0,
  ZV_INVALID_ARGUMENT = 1,
  ZV_INVALID_IMAGE = 2,
  ZV_UNSUPPORTED_FORMAT = 3,
  ZV_OUT_OF_MEMORY = 4
} zv_status_t;

typedef struct zv_plant_analysis_out_t {
  uint32_t size;
  uint8_t quality_passed;
  uint8_t is_blurry;
  uint8_t is_poorly_exposed;
  uint8_t has_excessive_glare;
  uint8_t card_detected;
  uint8_t _pad0[3];
  float blur_laplacian_var;
  float px_per_mm;
  float dew_masked_pct;
  float leaf_cover_pct;
  float healthy_leaf_pct;
  float chlorosis_pct;
  float necrosis_pct;
  float powdery_mildew_pct;
  float rust_pustule_pct;
  float eppo_severity_pct;
  uint32_t lesion_count;
  float mean_lesion_mm;
} zv_plant_analysis_out_t;

typedef struct zv_soil_surface_out_t {
  uint32_t size;
  uint8_t quality_passed;
  uint8_t calibration_status;
  uint8_t crusting_class;
  uint8_t _pad0;
  float blur_laplacian_var;
  float px_per_mm;
  float green_cover_pct;
  float residue_cover_pct;
  float bare_soil_pct;
  float ponded_water_pct;
  float glcm_contrast;
  float glcm_homogeneity;
  float erosion_rill_score;
  uint32_t tramline_count;
  uint32_t clod_count;
  float clod_d50_mm;
  float clod_d90_mm;
  float mean_lab_l;
  float mean_lab_a;
  float mean_lab_b;
  float moisture_proxy;
} zv_soil_surface_out_t;

typedef struct zv_vess_out_t {
  uint32_t size;
  uint8_t quality_passed;
  uint8_t card_detected;
  uint8_t _pad0[2];
  float blur_laplacian_var;
  float px_per_mm;
  float vess_sq_score;
  float horizontal_pan_score;
  float anaerobic_mottling_pct;
  float porosity_texture_contrast;
} zv_vess_out_t;

typedef struct zv_drone_box_out_t {
  float x1;
  float y1;
  float x2;
  float y2;
  float score;
  uint32_t class_id;
} zv_drone_box_out_t;

typedef struct zv_macro_waypoint_out_t {
  float norm_x;
  float norm_y;
  float target_altitude_m;
  float target_gsd_cm;
  float priority_score;
  float mean_drop;
  uint32_t area_px;
} zv_macro_waypoint_out_t;

typedef struct zv_bundle_eval_out_t {
  uint32_t size;
  uint8_t promotion_passed;
  uint8_t _pad0[3];
  float initial_loss;
  float final_loss;
  float best_temperature;
  float ece_before;
  float ece_after;
  float holdout_l1_macro_f1;
  float holdout_l2_macro_f1;
  float holdout_severity_mae;
  float holdout_mean_ood;
  uint32_t pseudo_accepted;
} zv_bundle_eval_out_t;

typedef struct {
  uint32_t size;
  uint32_t row_count;
  uint32_t plants_detected;
  uint32_t weed_patch_count;
  float row_angle_deg;
  float estimated_row_spacing_cm;
  float plants_per_m2;
  float emergence_uniformity_pct;
  float row_gap_pct;
  float crop_cover_pct;
  float inter_row_weed_cover_pct;
  float spot_spray_grid_8x8[64];
} zv_stand_and_weed_out_t;

uint32_t zv_version_v1(void);
uint32_t zv_backend_kind_v1(void);
zv_status_t zv_analyze_plant_encoded_v1(const uint8_t *bytes, size_t len, float min_blur_var, float known_px_per_mm, zv_plant_analysis_out_t *out);
zv_status_t zv_analyze_soil_encoded_v1(const uint8_t *bytes, size_t len, float min_blur_var, float known_px_per_mm, uint8_t has_dry_baseline, zv_soil_surface_out_t *out);
zv_status_t zv_analyze_vess_encoded_v1(const uint8_t *bytes, size_t len, float min_blur_var, float known_px_per_mm, zv_vess_out_t *out);
zv_status_t zv_analyze_stand_and_weeds_encoded_v1(const uint8_t *bytes, size_t len, float gsd_cm, zv_stand_and_weed_out_t *out);
zv_status_t zv_scan_drone_frame_encoded_v1(const uint8_t *bytes, size_t len, uint32_t tile_size, float overlap, float gsd_cm, zv_drone_box_out_t *out_boxes, size_t out_cap, size_t *out_count);
zv_status_t zv_scan_drone_frame_neural_v1(const uint8_t *bytes, size_t len, uint32_t tile_size, float overlap, float gsd_cm, void *encoder_handle, void *bundle_handle, zv_drone_box_out_t *out_boxes, size_t out_cap, size_t *out_count);
zv_status_t zv_multispectral_change_v1(const float *base_red, const float *base_nir, const float *curr_red, const float *curr_nir, uint32_t width, uint32_t height, float min_drop, float min_z, uint32_t min_patch_px, float weather_mult, zv_macro_waypoint_out_t *out_waypoints, size_t out_cap, size_t *out_count);
zv_status_t zv_multispectral_5band_change_v1(const float *base_green, const float *base_red, const float *base_red_edge, const float *base_nir, const float *curr_green, const float *curr_red, const float *curr_red_edge, const float *curr_nir, const float *curr_thermal_c, uint32_t width, uint32_t height, float min_drop, float min_z, uint32_t min_patch_px, float weather_mult, zv_macro_waypoint_out_t *out_waypoints, size_t out_cap, size_t *out_count);
zv_status_t zv_multispectral_geotiff_change_v1(const uint8_t *base_red_tiff, size_t base_red_len, const uint8_t *base_nir_tiff, size_t base_nir_len, const uint8_t *curr_red_tiff, size_t curr_red_len, const uint8_t *curr_nir_tiff, size_t curr_nir_len, float min_drop, float min_z, uint32_t min_patch_px, float weather_mult, zv_macro_waypoint_out_t *out_waypoints, size_t out_cap, size_t *out_count);
zv_status_t zv_score_neural_head_v1(const uint8_t *head_safetensors, size_t head_len, const float *embedding, size_t emb_dim, float temperature, float *out_l1_probs, float *out_l2_probs, size_t l2_cap, size_t *out_l2_len, float *out_severity_pct);
zv_status_t zv_train_head_v1(const float *embeddings, const uint32_t *l1_targets, const float *l2_targets, const float *severities, const uint8_t *tiers, size_t num_samples, size_t emb_dim, size_t num_classes, uint32_t epochs, float lr, uint8_t *out_buf, size_t out_cap, size_t *out_len, float *out_final_loss);
zv_status_t zv_encoder_load_v1(const uint8_t *safetensors_bytes, size_t len, uint32_t input_size_override, uint32_t num_heads, void **out_handle, size_t *out_embed_dim);
void zv_encoder_free_v1(void *handle);
zv_status_t zv_encoder_extract_encoded_v1(void *encoder_handle, const uint8_t *img_bytes, size_t img_len, uint8_t mask_foreground, float *out_emb, size_t emb_cap, size_t *out_dim);
zv_status_t zv_encoder_extract_tta_v1(void *encoder_handle, const uint8_t *img_bytes, size_t img_len, uint8_t mask_foreground, uint8_t tta_views, float *out_emb, size_t emb_cap, size_t *out_dim);
zv_status_t zv_encoder_extract_d4_batch_v1(void *encoder_handle, const uint8_t *img_bytes, size_t img_len, uint8_t mask_foreground, float *out_embs, size_t emb_cap_per_view, size_t *out_dim);
zv_status_t zv_extract_saliency_heatmap_v1(void *encoder_handle, const uint8_t *img_bytes, size_t img_len, uint8_t mask_foreground, size_t *out_grid_size, float *out_cells, size_t cells_cap, float *out_hotspot_box);
zv_status_t zv_extract_cam_heatmap_v1(void *encoder_handle, void *bundle_handle, const uint8_t *img_bytes, size_t img_len, uint8_t mask_foreground, size_t *out_grid_size, float *out_cells, size_t cells_cap, float *out_hotspot_box);
zv_status_t zv_extract_global_and_lesion_embs_v1(void *encoder_handle, const uint8_t *img_bytes, size_t img_len, uint8_t mask_foreground, float *out_embs, size_t emb_cap_per_view, size_t *out_dim, size_t *out_num_views, float *out_hotspot_box);
zv_status_t zv_multispectral_5band_geotiff_change_v1(const uint8_t *base_green_tiff, size_t base_green_len, const uint8_t *base_red_tiff, size_t base_red_len, const uint8_t *base_red_edge_tiff, size_t base_red_edge_len, const uint8_t *base_nir_tiff, size_t base_nir_len, const uint8_t *curr_green_tiff, size_t curr_green_len, const uint8_t *curr_red_tiff, size_t curr_red_len, const uint8_t *curr_red_edge_tiff, size_t curr_red_edge_len, const uint8_t *curr_nir_tiff, size_t curr_nir_len, const uint8_t *curr_thermal_tiff, size_t curr_thermal_len, float min_drop, float min_z, uint32_t min_patch_px, float weather_mult, zv_macro_waypoint_out_t *out_waypoints, size_t out_cap, size_t *out_count);
zv_status_t zv_bundle_add_prototype_v1(void *bundle_handle, uint32_t class_id, const float *embedding, size_t emb_dim);
zv_status_t zv_bundle_serialize_v1(void *bundle_handle, uint8_t *out_buf, size_t out_cap, size_t *out_len);
zv_status_t zv_convnext_load_v1(const uint8_t *safetensors_bytes, size_t len, uint32_t input_size, void **out_handle, size_t *out_embed_dim);
void zv_convnext_free_v1(void *handle);
zv_status_t zv_convnext_extract_tta_v1(void *handle, const uint8_t *img_bytes, size_t img_len, uint8_t tta_views, float *out_emb, size_t emb_cap, size_t *out_dim);
zv_status_t zv_bundle_load_v1(const uint8_t *safetensors_bytes, size_t len, void **out_handle, size_t *out_in_dim, size_t *out_num_classes, float *out_temperature);
void zv_bundle_free_v1(void *handle);
zv_status_t zv_bundle_get_l2_thresholds_v1(void *bundle_handle, float *out_thresholds, size_t cap, size_t *out_len);
zv_status_t zv_bundle_score_multiview_v1(void *bundle_handle, const float *views_emb, size_t num_views, size_t emb_dim, float *out_l1_probs, float *out_l2_probs, size_t l2_cap, size_t *out_l2_len, float *out_severity_pct, float *out_ood_distance, uint8_t *out_has_prototypes);
zv_status_t zv_train_calibrated_bundle_v1(const float *embeddings, const uint32_t *l1_targets, const float *l2_targets, const float *severities, const uint8_t *tiers, const uint8_t *split_ids, size_t num_samples, size_t emb_dim, size_t num_classes, uint32_t epochs, float lr, float min_holdout_f1, float max_ece, uint8_t *out_buf, size_t out_cap, size_t *out_len, zv_bundle_eval_out_t *out_eval);
zv_status_t zv_train_calibrated_multiview_bundle_v1(const float *embeddings, const uint32_t *l1_targets, const float *l2_targets, const float *severities, const uint8_t *tiers, const uint8_t *split_ids, const uint32_t *session_ids, size_t num_samples, size_t emb_dim, size_t num_classes, uint32_t epochs, float lr, float min_holdout_f1, float max_ece, uint8_t *out_buf, size_t out_cap, size_t *out_len, zv_bundle_eval_out_t *out_eval);

#ifdef __cplusplus
}
#endif

#endif
