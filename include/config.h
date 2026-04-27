#ifndef CONFIG_H_
#define CONFIG_H_

#include <cstddef>

#define DEFAULT_NUM_CLASSES 1000

// Tensor rank macros
#define TENSOR_RANK_NCHW 4
#define TENSOR_RANK_NF 2

// Tensor axis macros
#define AXIS_N 0
#define AXIS_C 1
#define AXIS_H 2
#define AXIS_W 3
#define AXIS_F 1

// Numerical constants
#define EPSILON 1e-8f

// Input specification
#define INPUT_CHANNELS 3
#define INPUT_HEIGHT 227
#define INPUT_WIDTH 227

// Conv Stack specification
#define CONV1_OUT_CHANNELS 96
#define CONV1_KERNEL 11
#define CONV1_STRIDE 4
#define CONV1_PAD 0
#define CONV1_GROUPS 1

#define CONV2_OUT_CHANNELS 256
#define CONV2_KERNEL 5
#define CONV2_STRIDE 1
#define CONV2_PAD 2
#define CONV2_GROUPS 2

#define CONV3_OUT_CHANNELS 384
#define CONV3_KERNEL 3
#define CONV3_STRIDE 1
#define CONV3_PAD 1
#define CONV3_GROUPS 1

#define CONV4_OUT_CHANNELS 256
#define CONV4_KERNEL 3
#define CONV4_STRIDE 1
#define CONV4_PAD 1
#define CONV4_GROUPS 2

#define CONV5_OUT_CHANNELS 256
#define CONV5_KERNEL 3
#define CONV5_STRIDE 1
#define CONV5_PAD 1
#define CONV5_GROUPS 2

// LRN specification
#define LRN_SIZE 5
#define LRN_ALPHA 1e-4f
#define LRN_BETA 0.75f
#define LRN_K 2.0f

// Pool specification
#define POOL_KERNEL 3
#define POOL_STRIDE 2
#define POOL_PAD 0

// Classifier specification
#define FINAL_FEATURE_MAP 6
#define FC_HIDDEN_FEATURES 4096
#define FC6_IN_FEATURES (CONV5_OUT_CHANNELS * FINAL_FEATURE_MAP * FINAL_FEATURE_MAP)
#define DROPOUT_PROBABILITY 0.5f

// Deterministic seed offsets
#define SEED_OFFSET_CONV1 1
#define SEED_OFFSET_CONV2 2
#define SEED_OFFSET_CONV3 3
#define SEED_OFFSET_CONV4 4
#define SEED_OFFSET_CONV5 5
#define SEED_OFFSET_FC6 6
#define SEED_OFFSET_FC7 7
#define SEED_OFFSET_FC8 8
#define SEED_OFFSET_DROPOUT1 9
#define SEED_OFFSET_DROPOUT2 10

#endif // CONFIG_H_
