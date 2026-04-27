#ifndef ALEXNET_H_
#define ALEXNET_H_

#include <cstddef>
#include <cstdint>

#include "config.h"
#include "conv2d.h"
#include "dropout.h"
#include "linear.h"
#include "lrn.h"
#include "maxpool2d.h"
#include "relu.h"
#include "softmax.h"
#include "tensor.h"

class AlexNet
{
public:
    explicit AlexNet(std::size_t num_classes = DEFAULT_NUM_CLASSES, std::uint32_t seed = 42);

    Tensor forward(const Tensor &input);
    Tensor predict_proba(const Tensor &input);

    void set_training(bool training) { training_ = training; }

private:
    Tensor Flatten(const Tensor &input) const;

    bool training_;

    Conv2D conv1_;
    Conv2D conv2_;
    Conv2D conv3_;
    Conv2D conv4_;
    Conv2D conv5_;

    ReLU relu_;
    LRN lrn1_;
    LRN lrn2_;
    MaxPool2D pool1_;
    MaxPool2D pool2_;
    MaxPool2D pool3_;

    Linear fc6_;
    Linear fc7_;
    Linear fc8_;

    Dropout dropout1_;
    Dropout dropout2_;
    Softmax softmax_;
};

#endif // ALEXNET_H_
