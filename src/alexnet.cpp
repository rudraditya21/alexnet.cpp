#include "alexnet.h"

#include <stdexcept>

AlexNet::AlexNet(std::size_t num_classes, std::uint32_t seed)
    : training_(false),
      conv1_(INPUT_CHANNELS, CONV1_OUT_CHANNELS,
             CONV1_KERNEL, CONV1_KERNEL,
             CONV1_STRIDE, CONV1_STRIDE, CONV1_PAD,
             CONV1_PAD, CONV1_GROUPS, true,
             seed + SEED_OFFSET_CONV1),
      conv2_(CONV1_OUT_CHANNELS, CONV2_OUT_CHANNELS,
             CONV2_KERNEL, CONV2_KERNEL,
             CONV2_STRIDE, CONV2_STRIDE, CONV2_PAD,
             CONV2_PAD, CONV2_GROUPS, true,
             seed + SEED_OFFSET_CONV2),
      conv3_(CONV2_OUT_CHANNELS, CONV3_OUT_CHANNELS,
             CONV3_KERNEL, CONV3_KERNEL,
             CONV3_STRIDE, CONV3_STRIDE, CONV3_PAD,
             CONV3_PAD, CONV3_GROUPS, true,
             seed + SEED_OFFSET_CONV3),
      conv4_(CONV3_OUT_CHANNELS, CONV4_OUT_CHANNELS,
             CONV4_KERNEL, CONV4_KERNEL,
             CONV4_STRIDE, CONV4_STRIDE, CONV4_PAD,
             CONV4_PAD, CONV4_GROUPS, true,
             seed + SEED_OFFSET_CONV4),
      conv5_(CONV4_OUT_CHANNELS, CONV5_OUT_CHANNELS,
             CONV5_KERNEL, CONV5_KERNEL,
             CONV5_STRIDE, CONV5_STRIDE, CONV5_PAD,
             CONV5_PAD, CONV5_GROUPS, true,
             seed + SEED_OFFSET_CONV5),
      relu_(),
      lrn1_(LRN_SIZE, LRN_ALPHA, LRN_BETA,
            LRN_K),
      lrn2_(LRN_SIZE, LRN_ALPHA, LRN_BETA,
            LRN_K),
      pool1_(POOL_KERNEL, POOL_KERNEL, POOL_STRIDE,
             POOL_STRIDE, POOL_PAD, POOL_PAD),
      pool2_(POOL_KERNEL, POOL_KERNEL, POOL_STRIDE,
             POOL_STRIDE, POOL_PAD, POOL_PAD),
      pool3_(POOL_KERNEL, POOL_KERNEL, POOL_STRIDE,
             POOL_STRIDE, POOL_PAD, POOL_PAD),
      fc6_(FC6_IN_FEATURES, FC_HIDDEN_FEATURES, true,
           seed + SEED_OFFSET_FC6),
      fc7_(FC_HIDDEN_FEATURES, FC_HIDDEN_FEATURES, true,
           seed + SEED_OFFSET_FC7),
      fc8_(FC_HIDDEN_FEATURES, num_classes, true,
           seed + SEED_OFFSET_FC8),
      dropout1_(DROPOUT_PROBABILITY, seed + SEED_OFFSET_DROPOUT1),
      dropout2_(DROPOUT_PROBABILITY, seed + SEED_OFFSET_DROPOUT2),
      softmax_() {}

Tensor AlexNet::Flatten(const Tensor &input) const
{
    if (input.ndim() != TENSOR_RANK_NCHW)
    {
        throw std::invalid_argument("Flatten expects rank 4 input");
    }
    const std::size_t n = input.dim(AXIS_N);
    const std::size_t features = input.dim(AXIS_C) * input.dim(AXIS_H) *
                                 input.dim(AXIS_W);

    Tensor output = input;
    output.reshape({n, features});
    return output;
}

Tensor AlexNet::forward(const Tensor &input)
{
    if (input.ndim() != TENSOR_RANK_NCHW)
    {
        throw std::invalid_argument("AlexNet expects input rank 4 (N, C, H, W)");
    }
    if (input.dim(AXIS_C) != INPUT_CHANNELS ||
        input.dim(AXIS_H) != INPUT_HEIGHT ||
        input.dim(AXIS_W) != INPUT_WIDTH)
    {
        throw std::invalid_argument(
            "AlexNet expects input shape (N, 3, 227, 227)");
    }

    Tensor x = conv1_.forward(input);
    x = relu_.forward(x);
    x = lrn1_.forward(x);
    x = pool1_.forward(x);

    x = conv2_.forward(x);
    x = relu_.forward(x);
    x = lrn2_.forward(x);
    x = pool2_.forward(x);

    x = conv3_.forward(x);
    x = relu_.forward(x);

    x = conv4_.forward(x);
    x = relu_.forward(x);

    x = conv5_.forward(x);
    x = relu_.forward(x);
    x = pool3_.forward(x);

    x = Flatten(x);
    x = fc6_.forward(x);
    x = relu_.forward(x);
    x = dropout1_.forward(x, training_);

    x = fc7_.forward(x);
    x = relu_.forward(x);
    x = dropout2_.forward(x, training_);

    x = fc8_.forward(x);
    return x;
}

Tensor AlexNet::predict_proba(const Tensor &input)
{
    return softmax_.forward(forward(input));
}
