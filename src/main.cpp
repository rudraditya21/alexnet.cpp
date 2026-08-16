#include <algorithm>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include "alexnet.h"
#include "config.h"
#include "softmax.h"
#include "tensor.h"

int main()
{
    try
    {
        AlexNet model(DEFAULT_NUM_CLASSES, 1234);

        Tensor input({1, INPUT_CHANNELS, INPUT_HEIGHT,
                      INPUT_WIDTH},
                     0.0f);

        for (std::size_t i = 0; i < input.numel(); ++i)
        {
            input[i] = static_cast<float>(i % 255) / 255.0f;
        }

        const Tensor logits = model.forward(input);
        Softmax softmax;
        const Tensor probs = softmax.forward(logits);

        std::cout << "Logits shape: [" << logits.dim(AXIS_N) << ", "
                  << logits.dim(AXIS_F)
                  << "]\n";

        std::cout << "First 10 probabilities: ";
        const std::size_t limit = std::min<std::size_t>(10, probs.dim(AXIS_F));
        std::cout << std::fixed << std::setprecision(6);
        for (std::size_t i = 0; i < limit; ++i)
        {
            std::cout << probs[i] << (i + 1 == limit ? '\n' : ' ');
        }
    }
    catch (const std::exception &ex)
    {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}
