#include <iostream>
#include <vector>
#include <cmath>
#include <stdexcept>
#include <numeric>
#include <algorithm>
#include <random>
#include <functional>

//---------------------------------------------------
// Activation and Normalization Enums
//---------------------------------------------------
enum ActivationType {
    Sigmoid,
    ReLU,
    Tanh,
    Softplus,
    Binary,
    Ternary
};

enum NormalizationType {
    None,
    Euclidean,
    MinMax,
    ZScore,
    Robust
};

//---------------------------------------------------
// Activation Functions and Derivatives
//---------------------------------------------------
const std::function<float(float)> sigmoid = [](float x) {
    return 1.0f / (1.0f + std::exp(-x));
};
const std::function<float(float)> relu = [](float x) {
    return (x > 0.0f) ? x : 0.0f;
};
const std::function<float(float)> tanh_act = [](float x) {
    return std::tanh(x);
};
const std::function<float(float)> softplus = [](float x) {
    return std::log(1.0f + std::exp(x));
};
const std::function<float(float)> binary = [](float x) {
    return (x >= 0.0f) ? 1.0f : -1.0f;
};
const std::function<float(float)> ternary = [](float x) {
    return (x > 0.1f) ? 1.0f : (x < -0.1f) ? -1.0f : 0.0f;
};

const std::function<float(float)> sigmoid_deriv = [](float activated) {
    return activated * (1.0f - activated);
};
const std::function<float(float)> relu_deriv = [](float activated) {
    return (activated > 0.0f) ? 1.0f : 0.0f;
};
const std::function<float(float)> tanh_deriv = [](float activated) {
    return 1.0f - activated * activated;
};

std::function<float(float)> getActivationFunction(ActivationType actType) {
    switch (actType) {
        case Sigmoid: return sigmoid;
        case ReLU: return relu;
        case Tanh: return tanh_act;
        case Softplus: return softplus;
        case Binary: return binary;
        case Ternary: return ternary;
        default: throw std::runtime_error("Unsupported activation type.");
    }
}

std::function<float(float)> getDerivativeFunction(ActivationType actType) {
    switch (actType) {
        case Sigmoid: return sigmoid_deriv;
        case ReLU: return relu_deriv;
        case Tanh: return tanh_deriv;
        default: return [](float){ return 1.0f; };
    }
}

//---------------------------------------------------
// Normalization Function (C++11 compatible)
//---------------------------------------------------
std::vector<float> applyNormalization(const std::vector<float>& input, NormalizationType normType) {
    if (normType == None)
        return input;
    std::vector<float> result(input);
    switch (normType) {
        case Euclidean: {
            float sumSquares = 0.0f;
            for (size_t i = 0; i < input.size(); ++i)
                sumSquares += input[i] * input[i];
            float norm = std::sqrt(sumSquares);
            if (norm > 0.0f)
                for (size_t i = 0; i < result.size(); ++i)
                    result[i] /= norm;
            break;
        }
        case MinMax: {
            std::pair<std::vector<float>::const_iterator, std::vector<float>::const_iterator> minmax =
                std::minmax_element(input.begin(), input.end());
            float minVal = *minmax.first;
            float maxVal = *minmax.second;
            float range = maxVal - minVal;
            if (range == 0.0f)
                std::fill(result.begin(), result.end(), 0.0f);
            else
                for (size_t i = 0; i < result.size(); ++i)
                    result[i] = (result[i] - minVal) / range;
            break;
        }
        case ZScore: {
            float mean = std::accumulate(input.begin(), input.end(), 0.0f) / input.size();
            float sqSum = 0.0f;
            for (size_t i = 0; i < input.size(); ++i) {
                float diff = input[i] - mean;
                sqSum += diff * diff;
            }
            float stdev = std::sqrt(sqSum / input.size());
            if (stdev == 0.0f)
                std::fill(result.begin(), result.end(), 0.0f);
            else
                for (size_t i = 0; i < result.size(); ++i)
                    result[i] = (result[i] - mean) / stdev;
            break;
        }
        case Robust: {
            std::vector<float> sorted = input;
            std::sort(sorted.begin(), sorted.end());
            float median;
            size_t n = sorted.size();
            if (n % 2 == 0)
                median = (sorted[n/2 - 1] + sorted[n/2]) / 2.0f;
            else
                median = sorted[n/2];
            float q1 = sorted[n/4];
            float q3 = sorted[(3 * n)/4];
            float iqr = q3 - q1;
            if (iqr == 0.0f)
                std::fill(result.begin(), result.end(), 0.0f);
            else
                for (size_t i = 0; i < result.size(); ++i)
                    result[i] = (result[i] - median) / iqr;
            break;
        }
        default:
            break;
    }
    return result;
}

//---------------------------------------------------
// Random Number Generator Helper
//---------------------------------------------------
float randomFloat() {
    static std::random_device rd;
    static std::mt19937 gen(rd());
    static std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
    return dis(gen);
}

//---------------------------------------------------
// Neuron Class
//---------------------------------------------------
class Neuron {
public:
    Neuron(const std::vector<float>& weights, float bias,
           ActivationType actType = Sigmoid,
           NormalizationType normType = None)
        : weights(weights), bias(bias), actType(actType), normType(normType)
    {
        if (weights.empty())
            throw std::runtime_error("Weights vector cannot be empty.");
    }

    float getOutput(const std::vector<float>& input, float threshold = 0.0f) const {
        if (input.size() != weights.size())
            throw std::runtime_error("Input and weight vector sizes do not match.");
        if (input.empty())
            throw std::runtime_error("Input vector cannot be empty.");
        std::vector<float> normInput = (normType == None) ? input : applyNormalization(input, normType);
        float weightedSum = std::inner_product(normInput.begin(), normInput.end(), weights.begin(), 0.0f) + bias;
        float activation = activate(weightedSum, actType);
        if (threshold != 0.0f && actType == Sigmoid)
            return (activation >= threshold) ? 1.0f : 0.0f;
        return activation;
    }

    void applyGradient(const std::vector<float>& weightGradients, float biasGradient, float learningRate) {
        if (weightGradients.size() != weights.size())
            throw std::runtime_error("Weight gradient size mismatch.");
        for (size_t i = 0; i < weights.size(); ++i)
            weights[i] -= learningRate * weightGradients[i];
        bias -= learningRate * biasGradient;
    }

    const std::vector<float>& getWeights() const { return weights; }

    ActivationType getActivationType() const { return actType; }

    static float activationDerivative(float activated, ActivationType actType) {
        switch (actType) {
            case Sigmoid: return activated * (1.0f - activated);
            case Tanh: return 1.0f - activated * activated;
            case ReLU: return (activated > 0.0f) ? 1.0f : 0.0f;
            default: return 1.0f;
        }
    }

private:
    std::vector<float> weights;
    float bias;
    ActivationType actType;
    NormalizationType normType;

    static float activate(float x, ActivationType actType) {
        switch (actType) {
            case Sigmoid: return sigmoid(x);
            case ReLU: return relu(x);
            case Tanh: return tanh_act(x);
            case Softplus: return softplus(x);
            case Binary: return binary(x);
            case Ternary:
                return (x > 0.1f) ? 1.0f : (x < -0.1f) ? -1.0f : 0.0f;
            default: throw std::runtime_error("Unsupported activation type.");
        }
    }
};

//---------------------------------------------------
// Layer Class
//---------------------------------------------------
enum LayerType { InputLayer, HiddenLayer, OutputLayer };

class Layer {
public:
    Layer(LayerType type, size_t numNeurons, size_t numInputs = 0,
          ActivationType actType = Sigmoid, NormalizationType normType = None)
        : type(type)
    {
        if (type == InputLayer) {
            inputSize = numNeurons;
            layerOutput.resize(numNeurons);
        } else {
            if (numInputs == 0)
                throw std::runtime_error("Number of inputs must be > 0 for non-input layers.");
            for (size_t i = 0; i < numNeurons; ++i) {
                std::vector<float> neuronWeights;
                for (size_t j = 0; j < numInputs; ++j)
                    neuronWeights.push_back(randomFloat());
                float bias = randomFloat();
                neurons.push_back(Neuron(neuronWeights, bias, actType, normType));
            }
            layerOutput.resize(neurons.size());
        }
    }

    std::vector<float> forward(const std::vector<float>& input) {
        if (type == InputLayer) {
            layerOutput = input;
            return input;
        } else {
            std::vector<float> outputs;
            for (size_t i = 0; i < neurons.size(); ++i)
                outputs.push_back(neurons[i].getOutput(input));
            layerOutput = outputs;
            return outputs;
        }
    }

    std::vector<std::vector<float>> getWeightMatrix() const {
        if (type == InputLayer) return {};
        size_t numInputs = neurons[0].getWeights().size();
        std::vector<std::vector<float>> weightMatrix(numInputs, std::vector<float>(neurons.size()));
        for (size_t j = 0; j < neurons.size(); ++j) {
            const std::vector<float>& neuronWeights = neurons[j].getWeights();
            for (size_t k = 0; k < numInputs; ++k)
                weightMatrix[k][j] = neuronWeights[k];
        }
        return weightMatrix;
    }

    Neuron& getNeuron(size_t index) { return neurons.at(index); }
    const Neuron& getNeuron(size_t index) const { return neurons.at(index); }

    size_t getNeuronCount() const {
        return (type == InputLayer) ? inputSize : neurons.size();
    }

    const std::vector<float>& getLayerOutput() const { return layerOutput; }

private:
    LayerType type;
    std::vector<Neuron> neurons;
    size_t inputSize;
    std::vector<float> layerOutput;
};

//---------------------------------------------------
// Network Class
//---------------------------------------------------
class Network {
public:
    Network(size_t numInput, const std::vector<size_t>& hiddenLayerSizes, size_t numOutput) {
        layers.push_back(Layer(InputLayer, numInput));
        size_t prevCount = numInput;
        for (size_t i = 0; i < hiddenLayerSizes.size(); ++i) {
            layers.push_back(Layer(HiddenLayer, hiddenLayerSizes[i], prevCount, Tanh, None));
            prevCount = hiddenLayerSizes[i];
        }
        layers.push_back(Layer(OutputLayer, numOutput, prevCount, Sigmoid, None));
    }

    std::vector<float> feedForward(const std::vector<float>& input) {
        std::vector<float> currentOutput = input;
        for (size_t i = 0; i < layers.size(); ++i)
            currentOutput = layers[i].forward(currentOutput);
        return currentOutput;
    }

    void train(const std::vector<float>& input, const std::vector<float>& target, float learningRate) {
        feedForward(input); // Forward pass.
        std::vector<float> delta;
        for (int l = static_cast<int>(layers.size()) - 1; l >= 1; --l) {
            if (l == static_cast<int>(layers.size()) - 1) {
                delta = layers[l].getLayerOutput();
                if (delta.size() != target.size())
                    throw std::runtime_error("Target size does not match output size.");
                for (size_t i = 0; i < delta.size(); ++i)
                    delta[i] -= target[i];
            } else {
                std::vector<std::vector<float>> W_next = layers[l + 1].getWeightMatrix();
                size_t numNeurons = layers[l].getNeuronCount();
                std::vector<float> result(numNeurons, 0.0f);
                for (size_t k = 0; k < numNeurons; ++k) {
                    for (size_t j = 0; j < delta.size(); ++j)
                        result[k] += W_next[k][j] * delta[j];
                }
                const std::vector<float>& a_l = layers[l].getLayerOutput();
                delta.resize(numNeurons);
                for (size_t k = 0; k < numNeurons; ++k) {
                    float deriv = Neuron::activationDerivative(a_l[k],
                                     layers[l].getNeuron(k).getActivationType());
                    delta[k] = result[k] * deriv;
                }
            }
            const std::vector<float>& a_prev = layers[l - 1].getLayerOutput();
            for (size_t j = 0; j < layers[l].getNeuronCount(); ++j) {
                std::vector<float> weightGradients(a_prev.size());
                for (size_t k = 0; k < a_prev.size(); ++k)
                    weightGradients[k] = delta[j] * a_prev[k];
                float biasGradient = delta[j];
                layers[l].getNeuron(j).applyGradient(weightGradients, biasGradient, learningRate);
            }
        }
    }

private:
    std::vector<Layer> layers;
};

//---------------------------------------------------
// Helper Functions for Auto-Configuration and Evaluation
//---------------------------------------------------
Network autoConfigureNetwork(const std::vector<std::vector<float>>& trainingInputs,
                             const std::vector<std::vector<float>>& trainingTargets,
                             float desiredAccuracy) {
    size_t datasetSize = trainingInputs.size();
    size_t numInput = trainingInputs[0].size();
    size_t numOutput = trainingTargets[0].size();
    std::vector<size_t> hiddenLayerSizes;

    if (datasetSize < 50) {
         hiddenLayerSizes.push_back((numInput + numOutput) * 2);
    } else if (datasetSize < 200) {
         hiddenLayerSizes.push_back((numInput + numOutput) * 3);
         hiddenLayerSizes.push_back((numInput + numOutput) * 2);
    } else {
         hiddenLayerSizes.push_back((numInput + numOutput) * 4);
         hiddenLayerSizes.push_back((numInput + numOutput) * 3);
         hiddenLayerSizes.push_back((numInput + numOutput) * 2);
    }

    if (desiredAccuracy > 0.95f) {
         for (size_t i = 0; i < hiddenLayerSizes.size(); ++i)
             hiddenLayerSizes[i] = static_cast<size_t>(hiddenLayerSizes[i] * 1.5);
    }

    std::cout << "Auto-configured network architecture:" << std::endl;
    std::cout << "Input neurons: " << numInput << std::endl;
    for (size_t i = 0; i < hiddenLayerSizes.size(); ++i)
        std::cout << "Hidden layer " << i+1 << " neurons: " << hiddenLayerSizes[i] << std::endl;
    std::cout << "Output neurons: " << numOutput << std::endl;

    return Network(numInput, hiddenLayerSizes, numOutput);
}

float computeAccuracy(Network &network,
                      const std::vector<std::vector<float>> &inputs,
                      const std::vector<std::vector<float>> &targets) {
    int correct = 0;
    int total = inputs.size();
    for (size_t i = 0; i < inputs.size(); i++) {
         std::vector<float> output = network.feedForward(inputs[i]);
         bool sampleCorrect = true;
         if (output.size() != targets[i].size())
              throw std::runtime_error("Mismatch between output and target size in accuracy computation.");
         for (size_t j = 0; j < output.size(); j++) {
              int predicted = (output[j] >= 0.5f) ? 1 : 0;
              if (predicted != static_cast<int>(targets[i][j])) {
                  sampleCorrect = false;
                  break;
              }
         }
         if (sampleCorrect)
             correct++;
    }
    return static_cast<float>(correct) / total;
}

//---------------------------------------------------
// Main Function
//---------------------------------------------------
int main() {
    // XOR dataset demonstration.
    std::vector<std::vector<float>> trainingInputs = {
         {0.0f, 0.0f},
         {0.0f, 1.0f},
         {1.0f, 0.0f},
         {1.0f, 1.0f}
    };

    std::vector<std::vector<float>> trainingTargets = {
         {0.0f},
         {1.0f},
         {1.0f},
         {0.0f}
    };

    // Ask user for desired accuracy.
    float desiredAccuracy = 0.95f;
    std::cout << "Enter desired accuracy (between 0 and 1, e.g., 0.95): ";
    std::cin >> desiredAccuracy;

    // Auto-configure network.
    Network network = autoConfigureNetwork(trainingInputs, trainingTargets, desiredAccuracy);

    float learningRate = 0.1f;
    int maxEpochs = 10000;
    int epoch = 0;
    for (; epoch < maxEpochs; epoch++) {
         for (size_t i = 0; i < trainingInputs.size(); i++)
              network.train(trainingInputs[i], trainingTargets[i], learningRate);

         if (epoch % 1000 == 0) {
              float acc = computeAccuracy(network, trainingInputs, trainingTargets);
              std::cout << "Epoch " << epoch << " - Training Accuracy: " << acc << std::endl;
              if (acc >= desiredAccuracy) {
                   std::cout << "Desired accuracy reached at epoch " << epoch << "." << std::endl;
                   break;
              }
         }
    }

    std::cout << "\nFinal outputs on the training data:" << std::endl;
    for (size_t i = 0; i < trainingInputs.size(); i++) {
         std::vector<float> output = network.feedForward(trainingInputs[i]);
         std::cout << "Input: (" << trainingInputs[i][0] << ", " << trainingInputs[i][1]
                   << ") -> Output: " << output[0] << std::endl;
    }

    return 0;
}
