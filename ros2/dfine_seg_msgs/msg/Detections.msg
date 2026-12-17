# D-FINE-seg instance results for one frame: detect, segment and kpts engines. Field names follow
# the Python API's result dict (docs/api.md: boxes, labels, scores, kpts, masks). Pixel
# coordinates are camera-image pixels (the node's ~/camera_info), not the network input's.

std_msgs/Header header  # stamp: start of exposure of the frame

float32[] boxes   # [N * 4]: x1, y1, x2, y2 of each detection
int32[] labels    # [N]: class ids
float32[] scores  # [N]: confidence

# kpts engines: num_kpts points per detection, all of them (threshold presence yourself).
uint32 num_kpts   # K (0 for the other engines)
float32[] kpts    # [N * K * 4]: x, y, presence, visible of each point

# segment engines: masks[i] is detection i's mask (mono8, 0/1), cropped to the pixels its box
# covers - outside them the full-image mask is 0 - and mask_rois[i] says where it sits:
# columns [x_offset, x_offset + width), rows [y_offset, y_offset + height). Over the node's
# mask budget the arrays end early (fewer than N). Empty for the other engines.
sensor_msgs/RegionOfInterest[] mask_rois
sensor_msgs/Image[] masks
