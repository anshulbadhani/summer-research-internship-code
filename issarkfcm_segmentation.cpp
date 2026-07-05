#define _USE_MATH_DEFINES
#include <iostream>
#include <vector>
#include <cmath>
#include <numeric>
#include <random>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <memory>
#include <string>
#include <fstream>
#include <sstream>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#ifndef M_SQRT1_2
#define M_SQRT1_2 0.70710678118654752440
#endif

template<typename T>
inline T clamp_val(T val, T min_val, T max_val) {
    return std::max(min_val, std::min(max_val, val));
}

// ============================================================================
// Enhanced ISSARKFCM Image Segmentation: Optimizer Comparison Framework
// Paper Baseline: PSO-CNN Initial Cluster Center Optimization
// Comparative Implementations: DE-CNN, WOA-CNN, GWO-CNN, BO-CNN
// ============================================================================

/**
 * @brief Standard Normal PDF phi(z)
 */
inline double normalPDF(double z) {
    return (1.0 / std::sqrt(2.0 * M_PI)) * std::exp(-0.5 * z * z);
}

/**
 * @brief Standard Normal CDF Phi(z) approximation
 */
inline double normalCDF(double z) {
    return 0.5 * erfc(-z * M_SQRT1_2);
}

// ----------------------------------------------------------------------------
// 1. COMPACT LENET-STYLE CNN ARCHITECTURE
// ----------------------------------------------------------------------------
/**
 * @class LeNetCNN
 * @brief Lightweight LeNet-style CNN taking n x n normalized image patches.
 * 
 * Architectural specification mapping to the paper:
 * - Input: n x n patch (single channel, e.g., 9x9 normalized MR intensity patch)
 * - Conv1: 6 kernels of size 5x5 with ReLU activation.
 * - Pool1: 2x2 Max Pooling (stride 2).
 * - Conv2: 12 kernels of size 5x5 with ReLU activation.
 * - Pool2: 2x2 Max Pooling (stride 2).
 * - Flatten -> FC1 (Hidden Layer) -> FC2 (Output Layer: 3 logits for WM, GM, CSF)
 * - Softmax activation producing membership probability distribution u_ik.
 */
class LeNetCNN {
public:
    static constexpr int PATCH_SIZE = 9;   // n = 9
    static constexpr int C1_FILTERS = 6;
    static constexpr int C1_KSIZE = 5;
    static constexpr int C1_PAD = 2;       // Same padding -> 9x9 feature map output
    static constexpr int P1_SIZE = 2;       // 9x9 -> 4x4 output
    
    static constexpr int C2_FILTERS = 12;
    static constexpr int C2_KSIZE = 5;
    static constexpr int C2_PAD = 2;       // Same padding -> 4x4 feature map output
    static constexpr int P2_SIZE = 2;       // 4x4 -> 2x2 output
    
    static constexpr int FLAT_DIM = C2_FILTERS * 2 * 2; // 12 * 2 * 2 = 48
    static constexpr int FC1_UNITS = 16;
    static constexpr int NUM_CLASSES = 3;  // WM (0), GM (1), CSF (2)

private:
    int off_c1_w, off_c1_b;
    int off_c2_w, off_c2_b;
    int off_fc1_w, off_fc1_b;
    int off_fc2_w, off_fc2_b;
    int total_weights;

public:
    LeNetCNN() {
        off_c1_w = 0;
        off_c1_b = off_c1_w + C1_FILTERS * 1 * C1_KSIZE * C1_KSIZE;          // 6 * 25 = 150
        off_c2_w = off_c1_b + C1_FILTERS;                                     // + 6 = 156
        off_c2_b = off_c2_w + C2_FILTERS * C1_FILTERS * C2_KSIZE * C2_KSIZE;  // 12 * 6 * 25 = 1800 -> 1956
        off_fc1_w = off_c2_b + C2_FILTERS;                                    // + 12 = 1968
        off_fc1_b = off_fc1_w + FLAT_DIM * FC1_UNITS;                         // 48 * 16 = 768 -> 2736
        off_fc2_w = off_fc1_b + FC1_UNITS;                                    // + 16 = 2752
        off_fc2_b = off_fc2_w + FC1_UNITS * NUM_CLASSES;                      // 16 * 3 = 48 -> 2800
        total_weights = off_fc2_b + NUM_CLASSES;                              // + 3 = 2803
    }

    int getNumWeights() const { return total_weights; }

    /**
     * @brief Perform forward pass on a single n x n patch.
     * @param patch Flattened image patch vector (size 81).
     * @param weights Flattened weight configuration vector from optimizer.
     * @return Vector of 3 probabilities (WM, GM, CSF) summing to 1.0.
     */
    std::vector<double> forward(const std::vector<double>& patch, const std::vector<double>& weights) const {
        // --- Layer 1: Conv1 (1 -> 6 channels, 5x5 kernel, pad 2, ReLU) ---
        std::vector<double> c1_out(C1_FILTERS * 9 * 9, 0.0);
        for (int f = 0; f < C1_FILTERS; ++f) {
            double bias = weights[off_c1_b + f];
            for (int r = 0; r < 9; ++r) {
                for (int c = 0; c < 9; ++c) {
                    double sum = bias;
                    for (int kr = 0; kr < 5; ++kr) {
                        for (int kc = 0; kc < 5; ++kc) {
                            int pr = r + kr - C1_PAD;
                            int pc = c + kc - C1_PAD;
                            if (pr >= 0 && pr < 9 && pc >= 0 && pc < 9) {
                                int p_idx = pr * 9 + pc;
                                int w_idx = off_c1_w + f * 25 + kr * 5 + kc;
                                sum += patch[p_idx] * weights[w_idx];
                            }
                        }
                    }
                    c1_out[f * 81 + r * 9 + c] = std::max(0.0, sum); // ReLU
                }
            }
        }

        // --- Layer 2: Pool1 (2x2 Max Pooling, stride 2) -> Output 6 x 4 x 4 ---
        std::vector<double> p1_out(C1_FILTERS * 4 * 4, 0.0);
        for (int f = 0; f < C1_FILTERS; ++f) {
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                    double max_val = -1e9;
                    for (int pr = 0; pr < 2; ++pr) {
                        for (int pc = 0; pc < 2; ++pc) {
                            int in_r = r * 2 + pr;
                            int in_c = c * 2 + pc;
                            max_val = std::max(max_val, c1_out[f * 81 + in_r * 9 + in_c]);
                        }
                    }
                    p1_out[f * 16 + r * 4 + c] = max_val;
                }
            }
        }

        // --- Layer 3: Conv2 (6 -> 12 channels, 5x5 kernel, pad 2, ReLU) ---
        std::vector<double> c2_out(C2_FILTERS * 4 * 4, 0.0);
        for (int f = 0; f < C2_FILTERS; ++f) {
            double bias = weights[off_c2_b + f];
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                    double sum = bias;
                    for (int in_f = 0; in_f < C1_FILTERS; ++in_f) {
                        for (int kr = 0; kr < 5; ++kr) {
                            for (int kc = 0; kc < 5; ++kc) {
                                int pr = r + kr - C2_PAD;
                                int pc = c + kc - C2_PAD;
                                if (pr >= 0 && pr < 4 && pc >= 0 && pc < 4) {
                                    int in_idx = in_f * 16 + pr * 4 + pc;
                                    int w_idx = off_c2_w + (f * C1_FILTERS + in_f) * 25 + kr * 5 + kc;
                                    sum += p1_out[in_idx] * weights[w_idx];
                                }
                            }
                        }
                    }
                    c2_out[f * 16 + r * 4 + c] = std::max(0.0, sum); // ReLU
                }
            }
        }

        // --- Layer 4: Pool2 (2x2 Max Pooling, stride 2) -> Output 12 x 2 x 2 ---
        std::vector<double> p2_out(FLAT_DIM, 0.0);
        for (int f = 0; f < C2_FILTERS; ++f) {
            for (int r = 0; r < 2; ++r) {
                for (int c = 0; c < 2; ++c) {
                    double max_val = -1e9;
                    for (int pr = 0; pr < 2; ++pr) {
                        for (int pc = 0; pc < 2; ++pc) {
                            int in_r = r * 2 + pr;
                            int in_c = c * 2 + pc;
                            max_val = std::max(max_val, c2_out[f * 16 + in_r * 4 + in_c]);
                        }
                    }
                    p2_out[f * 4 + r * 2 + c] = max_val;
                }
            }
        }

        // --- Layer 5: FC1 (48 -> 16 units, ReLU) ---
        std::vector<double> fc1_out(FC1_UNITS, 0.0);
        for (int i = 0; i < FC1_UNITS; ++i) {
            double sum = weights[off_fc1_b + i];
            for (int j = 0; j < FLAT_DIM; ++j) {
                sum += p2_out[j] * weights[off_fc1_w + i * FLAT_DIM + j];
            }
            fc1_out[i] = std::max(0.0, sum);
        }

        // --- Layer 6: FC2 / Output Layer (16 -> 3 units) ---
        std::vector<double> logits(NUM_CLASSES, 0.0);
        for (int i = 0; i < NUM_CLASSES; ++i) {
            double sum = weights[off_fc2_b + i];
            for (int j = 0; j < FC1_UNITS; ++j) {
                sum += fc1_out[j] * weights[off_fc2_w + i * FC1_UNITS + j];
            }
            logits[i] = sum;
        }

        // --- Softmax Activation ---
        double max_logit = *std::max_element(logits.begin(), logits.end());
        double sum_exp = 0.0;
        std::vector<double> probs(NUM_CLASSES, 0.0);
        for (int i = 0; i < NUM_CLASSES; ++i) {
            probs[i] = std::exp(logits[i] - max_logit);
            sum_exp += probs[i];
        }
        for (int i = 0; i < NUM_CLASSES; ++i) {
            probs[i] /= sum_exp;
        }

        return probs;
    }

    /**
     * @brief Evaluate loss (cost) of CNN weights on patch dataset (Cross-Entropy Loss).
     * Lower loss corresponds to higher fitness.
     */
    double evaluateLoss(const std::vector<double>& weights, 
                         const std::vector<std::vector<double>>& patches, 
                         const std::vector<int>& labels) const {
        double total_loss = 0.0;
        const double eps = 1e-12;
        for (size_t k = 0; k < patches.size(); ++k) {
            std::vector<double> probs = forward(patches[k], weights);
            int target = labels[k];
            total_loss -= std::log(probs[target] + eps);
        }
        return total_loss / patches.size();
    }
};

// ----------------------------------------------------------------------------
// 2. OPTIMIZER INTERFACE & RESULT STRUCTURE
// ----------------------------------------------------------------------------
struct OptimizationResult {
    std::string algorithmName;
    std::vector<double> bestWeights;
    double bestLoss;                    // Minimized cost (Cross Entropy Loss)
    double executionTimeMs;
    std::vector<double> clusterCenters; // V_0 (WM), V_1 (GM), V_2 (CSF)
};

class Optimizer {
protected:
    int populationSize;
    int maxIterations;
    int dimension;

public:
    Optimizer(int popSize, int maxIter, int dim)
        : populationSize(popSize), maxIterations(maxIter), dimension(dim) {}
    virtual ~Optimizer() = default;

    /**
     * @brief Compute optimal initial cluster centers V_i for ISSARKFCM from best CNN output.
     * Paper Equation: V_i = sum_k ( (u_ik)^m * I_k ) / sum_k ( (u_ik)^m ) with fuzzy exponent m = 2.0
     */
    std::vector<double> calculateClusterCenters(const LeNetCNN& cnn, 
                                                 const std::vector<double>& weights,
                                                 const std::vector<std::vector<double>>& patches,
                                                 const std::vector<double>& patchCenterIntensities) const {
        const int numClasses = LeNetCNN::NUM_CLASSES;
        const double m = 2.0; // Fuzzy weighting exponent
        std::vector<double> num(numClasses, 0.0);
        std::vector<double> den(numClasses, 0.0);

        for (size_t k = 0; k < patches.size(); ++k) {
            std::vector<double> u = cnn.forward(patches[k], weights);
            double intensity = patchCenterIntensities[k];
            for (int i = 0; i < numClasses; ++i) {
                double u_m = std::pow(u[i], m);
                num[i] += u_m * intensity;
                den[i] += u_m;
            }
        }

        std::vector<double> V(numClasses, 0.0);
        for (int i = 0; i < numClasses; ++i) {
            V[i] = (den[i] > 1e-9) ? (num[i] / den[i]) : 0.0;
        }
        return V;
    }

    virtual OptimizationResult optimize(const LeNetCNN& cnn, 
                                        const std::vector<std::vector<double>>& patches, 
                                        const std::vector<int>& labels,
                                        const std::vector<double>& patchCenterIntensities) = 0;
};

// ----------------------------------------------------------------------------
// 3. OPTIMIZATION ALGORITHMS IMPLEMENTATIONS
// ----------------------------------------------------------------------------

/**
 * @class PSO_CNN
 * @brief Particle Swarm Optimization for CNN weight optimization (Paper Baseline).
 * Parameters from research paper: c1=c2=1.70, inertia weight w decaying from 0.9 to 0.4.
 */
class PSO_CNN : public Optimizer {
private:
    double c1;
    double c2;

public:
    PSO_CNN(int popSize, int maxIter, int dim, double c1_val = 1.70, double c2_val = 1.70)
        : Optimizer(popSize, maxIter, dim), c1(c1_val), c2(c2_val) {}

    OptimizationResult optimize(const LeNetCNN& cnn, 
                                const std::vector<std::vector<double>>& patches, 
                                const std::vector<int>& labels,
                                const std::vector<double>& patchCenterIntensities) override {
        auto startTime = std::chrono::high_resolution_clock::now();
        std::mt19937 rng(999);
        std::uniform_real_distribution<double> init_pos(-0.5, 0.5);
        std::uniform_real_distribution<double> init_vel(-0.05, 0.05);
        std::uniform_real_distribution<double> rand01(0.0, 1.0);

        std::vector<std::vector<double>> pos(populationSize, std::vector<double>(dimension));
        std::vector<std::vector<double>> vel(populationSize, std::vector<double>(dimension));
        std::vector<std::vector<double>> pbest(populationSize, std::vector<double>(dimension));
        std::vector<double> pbest_score(populationSize, 1e9);

        std::vector<double> gbest(dimension);
        double gbest_score = 1e9;

        for (int i = 0; i < populationSize; ++i) {
            for (int d = 0; d < dimension; ++d) {
                pos[i][d] = init_pos(rng);
                vel[i][d] = init_vel(rng);
                pbest[i][d] = pos[i][d];
            }
            double loss = cnn.evaluateLoss(pos[i], patches, labels);
            pbest_score[i] = loss;
            if (loss < gbest_score) {
                gbest_score = loss;
                gbest = pos[i];
            }
        }

        for (int t = 0; t < maxIterations; ++t) {
            double w = 0.9 - t * (0.5 / maxIterations); // Inertia weight decreasing from 0.9 to 0.4

            for (int i = 0; i < populationSize; ++i) {
                for (int d = 0; d < dimension; ++d) {
                    double r1 = rand01(rng);
                    double r2 = rand01(rng);
                    vel[i][d] = w * vel[i][d] + c1 * r1 * (pbest[i][d] - pos[i][d]) + c2 * r2 * (gbest[d] - pos[i][d]);
                    pos[i][d] += vel[i][d];
                }

                double loss = cnn.evaluateLoss(pos[i], patches, labels);
                if (loss < pbest_score[i]) {
                    pbest_score[i] = loss;
                    pbest[i] = pos[i];
                    if (loss < gbest_score) {
                        gbest_score = loss;
                        gbest = pos[i];
                    }
                }
            }
        }

        auto endTime = std::chrono::high_resolution_clock::now();
        double execTime = std::chrono::duration<double, std::milli>(endTime - startTime).count();

        OptimizationResult res;
        res.algorithmName = "PSO-CNN";
        res.bestWeights = gbest;
        res.bestLoss = gbest_score;
        res.executionTimeMs = execTime;
        res.clusterCenters = calculateClusterCenters(cnn, gbest, patches, patchCenterIntensities);
        return res;
    }
};

/**
 * @class DE_CNN
 * @brief Differential Evolution for CNN weight optimization.
 */
class DE_CNN : public Optimizer {
private:
    double F;  
    double CR; 

public:
    DE_CNN(int popSize, int maxIter, int dim, double f_val = 0.8, double cr_val = 0.9)
        : Optimizer(popSize, maxIter, dim), F(f_val), CR(cr_val) {}

    OptimizationResult optimize(const LeNetCNN& cnn, 
                                const std::vector<std::vector<double>>& patches, 
                                const std::vector<int>& labels,
                                const std::vector<double>& patchCenterIntensities) override {
        auto startTime = std::chrono::high_resolution_clock::now();
        std::mt19937 rng(42);
        std::uniform_real_distribution<double> init_dist(-0.5, 0.5);
        std::uniform_real_distribution<double> rand01(0.0, 1.0);
        std::uniform_int_distribution<int> rand_dim(0, dimension - 1);

        std::vector<std::vector<double>> pop(populationSize, std::vector<double>(dimension));
        std::vector<double> fitness(populationSize);

        int best_idx = 0;
        double best_loss = 1e9;

        for (int i = 0; i < populationSize; ++i) {
            for (int d = 0; d < dimension; ++d) {
                pop[i][d] = init_dist(rng);
            }
            fitness[i] = cnn.evaluateLoss(pop[i], patches, labels);
            if (fitness[i] < best_loss) {
                best_loss = fitness[i];
                best_idx = i;
            }
        }

        std::vector<double> global_best = pop[best_idx];

        for (int iter = 0; iter < maxIterations; ++iter) {
            for (int i = 0; i < populationSize; ++i) {
                int r1, r2, r3;
                do { r1 = rng() % populationSize; } while (r1 == i);
                do { r2 = rng() % populationSize; } while (r2 == i || r2 == r1);
                do { r3 = rng() % populationSize; } while (r3 == i || r3 == r1 || r3 == r2);

                std::vector<double> trial(dimension);
                int j_rand = rand_dim(rng);
                for (int d = 0; d < dimension; ++d) {
                    if (rand01(rng) < CR || d == j_rand) {
                        trial[d] = pop[r1][d] + F * (pop[r2][d] - pop[r3][d]);
                    } else {
                        trial[d] = pop[i][d];
                    }
                }

                double trial_loss = cnn.evaluateLoss(trial, patches, labels);
                if (trial_loss <= fitness[i]) {
                    pop[i] = trial;
                    fitness[i] = trial_loss;
                    if (trial_loss < best_loss) {
                        best_loss = trial_loss;
                        global_best = trial;
                    }
                }
            }
        }

        auto endTime = std::chrono::high_resolution_clock::now();
        double execTime = std::chrono::duration<double, std::milli>(endTime - startTime).count();

        OptimizationResult res;
        res.algorithmName = "DE-CNN";
        res.bestWeights = global_best;
        res.bestLoss = best_loss;
        res.executionTimeMs = execTime;
        res.clusterCenters = calculateClusterCenters(cnn, global_best, patches, patchCenterIntensities);
        return res;
    }
};

/**
 * @class WOA_CNN
 * @brief Whale Optimization Algorithm for CNN weight optimization.
 */
class WOA_CNN : public Optimizer {
public:
    WOA_CNN(int popSize, int maxIter, int dim)
        : Optimizer(popSize, maxIter, dim) {}

    OptimizationResult optimize(const LeNetCNN& cnn, 
                                const std::vector<std::vector<double>>& patches, 
                                const std::vector<int>& labels,
                                const std::vector<double>& patchCenterIntensities) override {
        auto startTime = std::chrono::high_resolution_clock::now();
        std::mt19937 rng(123);
        std::uniform_real_distribution<double> init_dist(-0.5, 0.5);
        std::uniform_real_distribution<double> rand01(0.0, 1.0);
        std::uniform_real_distribution<double> rand_l(-1.0, 1.0);

        std::vector<std::vector<double>> whales(populationSize, std::vector<double>(dimension));
        std::vector<double> fitness(populationSize);

        std::vector<double> leader_pos(dimension);
        double leader_score = 1e9;

        for (int i = 0; i < populationSize; ++i) {
            for (int d = 0; d < dimension; ++d) {
                whales[i][d] = init_dist(rng);
            }
            fitness[i] = cnn.evaluateLoss(whales[i], patches, labels);
            if (fitness[i] < leader_score) {
                leader_score = fitness[i];
                leader_pos = whales[i];
            }
        }

        const double b = 1.0;

        for (int t = 0; t < maxIterations; ++t) {
            double a = 2.0 - t * (2.0 / maxIterations);

            for (int i = 0; i < populationSize; ++i) {
                double p = rand01(rng);
                std::vector<double> new_pos(dimension);

                if (p < 0.5) {
                    double r1 = rand01(rng), r2 = rand01(rng);
                    double A = 2.0 * a * r1 - a, C = 2.0 * r2;

                    if (std::abs(A) < 1.0) {
                        for (int d = 0; d < dimension; ++d) {
                            double D = std::abs(C * leader_pos[d] - whales[i][d]);
                            new_pos[d] = leader_pos[d] - A * D;
                        }
                    } else {
                        int rand_idx = rng() % populationSize;
                        std::vector<double> rand_whale = whales[rand_idx];
                        for (int d = 0; d < dimension; ++d) {
                            double D = std::abs(C * rand_whale[d] - whales[i][d]);
                            new_pos[d] = rand_whale[d] - A * D;
                        }
                    }
                } else {
                    double l = rand_l(rng);
                    for (int d = 0; d < dimension; ++d) {
                        double D_prime = std::abs(leader_pos[d] - whales[i][d]);
                        new_pos[d] = D_prime * std::exp(b * l) * std::cos(2.0 * M_PI * l) + leader_pos[d];
                    }
                }

                whales[i] = new_pos;
                fitness[i] = cnn.evaluateLoss(whales[i], patches, labels);

                if (fitness[i] < leader_score) {
                    leader_score = fitness[i];
                    leader_pos = whales[i];
                }
            }
        }

        auto endTime = std::chrono::high_resolution_clock::now();
        double execTime = std::chrono::duration<double, std::milli>(endTime - startTime).count();

        OptimizationResult res;
        res.algorithmName = "WOA-CNN";
        res.bestWeights = leader_pos;
        res.bestLoss = leader_score;
        res.executionTimeMs = execTime;
        res.clusterCenters = calculateClusterCenters(cnn, leader_pos, patches, patchCenterIntensities);
        return res;
    }
};

/**
 * @class GWO_CNN
 * @brief Grey Wolf Optimizer for CNN weight optimization.
 */
class GWO_CNN : public Optimizer {
public:
    GWO_CNN(int popSize, int maxIter, int dim)
        : Optimizer(popSize, maxIter, dim) {}

    OptimizationResult optimize(const LeNetCNN& cnn, 
                                const std::vector<std::vector<double>>& patches, 
                                const std::vector<int>& labels,
                                const std::vector<double>& patchCenterIntensities) override {
        auto startTime = std::chrono::high_resolution_clock::now();
        std::mt19937 rng(456);
        std::uniform_real_distribution<double> init_dist(-0.5, 0.5);
        std::uniform_real_distribution<double> rand01(0.0, 1.0);

        std::vector<std::vector<double>> wolves(populationSize, std::vector<double>(dimension));
        std::vector<double> fitness(populationSize);

        std::vector<double> alpha_pos(dimension), beta_pos(dimension), delta_pos(dimension);
        double alpha_score = 1e9, beta_score = 1e9, delta_score = 1e9;

        for (int i = 0; i < populationSize; ++i) {
            for (int d = 0; d < dimension; ++d) {
                wolves[i][d] = init_dist(rng);
            }
            fitness[i] = cnn.evaluateLoss(wolves[i], patches, labels);

            if (fitness[i] < alpha_score) {
                delta_score = beta_score; delta_pos = beta_pos;
                beta_score = alpha_score; beta_pos = alpha_pos;
                alpha_score = fitness[i]; alpha_pos = wolves[i];
            } else if (fitness[i] < beta_score) {
                delta_score = beta_score; delta_pos = beta_pos;
                beta_score = fitness[i]; beta_pos = wolves[i];
            } else if (fitness[i] < delta_score) {
                delta_score = fitness[i]; delta_pos = wolves[i];
            }
        }

        for (int t = 0; t < maxIterations; ++t) {
            double a = 2.0 - t * (2.0 / maxIterations);

            for (int i = 0; i < populationSize; ++i) {
                std::vector<double> new_pos(dimension);

                for (int d = 0; d < dimension; ++d) {
                    double r1 = rand01(rng), r2 = rand01(rng);
                    double A1 = 2.0 * a * r1 - a, C1 = 2.0 * r2;
                    double D_alpha = std::abs(C1 * alpha_pos[d] - wolves[i][d]);
                    double X1 = alpha_pos[d] - A1 * D_alpha;

                    r1 = rand01(rng); r2 = rand01(rng);
                    double A2 = 2.0 * a * r1 - a, C2 = 2.0 * r2;
                    double D_beta = std::abs(C2 * beta_pos[d] - wolves[i][d]);
                    double X2 = beta_pos[d] - A2 * D_beta;

                    r1 = rand01(rng); r2 = rand01(rng);
                    double A3 = 2.0 * a * r1 - a, C3 = 2.0 * r2;
                    double D_delta = std::abs(C3 * delta_pos[d] - wolves[i][d]);
                    double X3 = delta_pos[d] - A3 * D_delta;

                    new_pos[d] = (X1 + X2 + X3) / 3.0;
                }

                wolves[i] = new_pos;
                fitness[i] = cnn.evaluateLoss(wolves[i], patches, labels);

                if (fitness[i] < alpha_score) {
                    delta_score = beta_score; delta_pos = beta_pos;
                    beta_score = alpha_score; beta_pos = alpha_pos;
                    alpha_score = fitness[i]; alpha_pos = wolves[i];
                } else if (fitness[i] < beta_score) {
                    delta_score = beta_score; delta_pos = beta_pos;
                    beta_score = fitness[i]; beta_pos = wolves[i];
                } else if (fitness[i] < delta_score) {
                    delta_score = fitness[i]; delta_pos = wolves[i];
                }
            }
        }

        auto endTime = std::chrono::high_resolution_clock::now();
        double execTime = std::chrono::duration<double, std::milli>(endTime - startTime).count();

        OptimizationResult res;
        res.algorithmName = "GWO-CNN";
        res.bestWeights = alpha_pos;
        res.bestLoss = alpha_score;
        res.executionTimeMs = execTime;
        res.clusterCenters = calculateClusterCenters(cnn, alpha_pos, patches, patchCenterIntensities);
        return res;
    }
};

/**
 * @class BO_CNN
 * @brief Bayesian Optimization with Gaussian Process (GP) surrogate model and Expected Improvement (EI).
 */
class BO_CNN : public Optimizer {
private:
    double rbf_kernel(const std::vector<double>& x1, const std::vector<double>& x2, double length_scale = 2.0, double sigma_f = 1.0) const {
        double dist_sq = 0.0;
        for (size_t i = 0; i < x1.size(); ++i) {
            double diff = x1[i] - x2[i];
            dist_sq += diff * diff;
        }
        return sigma_f * sigma_f * std::exp(-dist_sq / (2.0 * length_scale * length_scale));
    }

public:
    BO_CNN(int numSamples, int maxIter, int dim)
        : Optimizer(numSamples, maxIter, dim) {}

    OptimizationResult optimize(const LeNetCNN& cnn, 
                                const std::vector<std::vector<double>>& patches, 
                                const std::vector<int>& labels,
                                const std::vector<double>& patchCenterIntensities) override {
        auto startTime = std::chrono::high_resolution_clock::now();
        std::mt19937 rng(789);
        std::uniform_real_distribution<double> init_dist(-0.5, 0.5);
        std::normal_distribution<double> step_dist(0.0, 0.05);

        int initial_obs = 10;
        std::vector<std::vector<double>> X_obs(initial_obs, std::vector<double>(dimension));
        std::vector<double> y_obs(initial_obs);

        double best_y = 1e9;
        std::vector<double> best_w(dimension);

        for (int i = 0; i < initial_obs; ++i) {
            for (int d = 0; d < dimension; ++d) {
                X_obs[i][d] = init_dist(rng);
            }
            y_obs[i] = cnn.evaluateLoss(X_obs[i], patches, labels);
            if (y_obs[i] < best_y) {
                best_y = y_obs[i];
                best_w = X_obs[i];
            }
        }

        const double xi = 0.01;

        for (int iter = 0; iter < maxIterations; ++iter) {
            int num_candidates = 25;
            double max_ei = -1.0;
            std::vector<double> next_candidate = best_w;

            for (int c = 0; c < num_candidates; ++c) {
                std::vector<double> cand(dimension);
                for (int d = 0; d < dimension; ++d) {
                    if (c < 18) {
                        cand[d] = best_w[d] + step_dist(rng);
                    } else {
                        cand[d] = init_dist(rng);
                    }
                }

                double num_mu = 0.0, den_mu = 0.0;
                double min_dist_sq = 1e9;
                for (size_t k = 0; k < X_obs.size(); ++k) {
                    double k_val = rbf_kernel(cand, X_obs[k]);
                    num_mu += k_val * y_obs[k];
                    den_mu += k_val;

                    double dist_sq = 0.0;
                    for (int d = 0; d < dimension; ++d) {
                        double diff = cand[d] - X_obs[k][d];
                        dist_sq += diff * diff;
                    }
                    min_dist_sq = std::min(min_dist_sq, dist_sq);
                }

                double mu = (den_mu > 1e-12) ? (num_mu / den_mu) : best_y;
                double sigma = std::sqrt(std::max(1e-6, 1.0 - std::exp(-min_dist_sq / 8.0)));

                double ei = 0.0;
                if (sigma > 1e-9) {
                    double Z = (best_y - mu - xi) / sigma;
                    ei = (best_y - mu - xi) * normalCDF(Z) + sigma * normalPDF(Z);
                }

                if (ei > max_ei) {
                    max_ei = ei;
                    next_candidate = cand;
                }
            }

            double new_y = cnn.evaluateLoss(next_candidate, patches, labels);
            X_obs.push_back(next_candidate);
            y_obs.push_back(new_y);

            if (new_y < best_y) {
                best_y = new_y;
                best_w = next_candidate;
            }
        }

        auto endTime = std::chrono::high_resolution_clock::now();
        double execTime = std::chrono::duration<double, std::milli>(endTime - startTime).count();

        OptimizationResult res;
        res.algorithmName = "BO-CNN";
        res.bestWeights = best_w;
        res.bestLoss = best_y;
        res.executionTimeMs = execTime;
        res.clusterCenters = calculateClusterCenters(cnn, best_w, patches, patchCenterIntensities);
        return res;
    }
};

// ----------------------------------------------------------------------------
// 4. MAIN BENCHMARK & SIMULATION PIPELINE
// ----------------------------------------------------------------------------
int main() {
    std::cout << "========================================================================\n";
    std::cout << " Enhanced ISSARKFCM Segmentation: CNN-Optimizer Comparison Benchmark   \n";
    std::cout << " Comparing Baseline PSO-CNN with DE-CNN, WOA-CNN, GWO-CNN, and BO-CNN    \n";
    std::cout << "========================================================================\n\n";

    LeNetCNN cnn;
    const int num_weights = cnn.getNumWeights();
    std::cout << "[+] LeNet-style CNN initialized. Total trainable parameters: " << num_weights << "\n";

    // --- Generate Mock MR Image Patch Dataset ---
    const int num_patches = 30;
    std::vector<std::vector<double>> patches(num_patches, std::vector<double>(81));
    std::vector<int> labels(num_patches);
    std::vector<double> patch_center_intensities(num_patches);

    std::mt19937 rng(100);
    std::normal_distribution<double> noise(0.0, 0.03);

    for (int k = 0; k < num_patches; ++k) {
        int label = k % 3; // 0: WM, 1: GM, 2: CSF
        labels[k] = label;

        double base_intensity = 0.0;
        if (label == 0) base_intensity = 0.85;      // WM
        else if (label == 1) base_intensity = 0.55; // GM
        else if (label == 2) base_intensity = 0.20; // CSF

        for (int p = 0; p < 81; ++p) {
            patches[k][p] = clamp_val(base_intensity + noise(rng), 0.0, 1.0);
        }
        patch_center_intensities[k] = patches[k][40]; // Center pixel (4,4) of 9x9 patch
    }
    std::cout << "[+] Mock MR Image Patch Dataset created: " << num_patches << " patches (WM, GM, CSF).\n\n";

    // --- Setup Optimizer Runs ---
    const int pop_size = 12;
    const int max_iter = 30;

    std::vector<std::unique_ptr<Optimizer>> optimizers;
    optimizers.push_back(std::make_unique<PSO_CNN>(pop_size, max_iter, num_weights)); // Paper Baseline
    optimizers.push_back(std::make_unique<DE_CNN>(pop_size, max_iter, num_weights));
    optimizers.push_back(std::make_unique<WOA_CNN>(pop_size, max_iter, num_weights));
    optimizers.push_back(std::make_unique<GWO_CNN>(pop_size, max_iter, num_weights));
    optimizers.push_back(std::make_unique<BO_CNN>(pop_size, max_iter, num_weights));

    std::vector<OptimizationResult> results;

    std::cout << "Starting side-by-side execution (including baseline PSO-CNN)...\n";
    std::cout << "------------------------------------------------------------------------\n";

    for (auto& opt : optimizers) {
        OptimizationResult res = opt->optimize(cnn, patches, labels, patch_center_intensities);
        results.push_back(res);
        std::cout << "  Finished: " << std::left << std::setw(10) << res.algorithmName 
                  << " | Best Loss: " << std::fixed << std::setprecision(5) << res.bestLoss 
                  << " | Time: " << std::setprecision(2) << res.executionTimeMs << " ms\n";
    }

    // --- Side-by-Side Comparison Table Output ---
    std::stringstream ss;
    ss << "\n=========================================================================================\n";
    ss << "                        EXPERIMENTAL COMPARISON SUMMARY RESULTS                          \n";
    ss << "=========================================================================================\n";
    ss << std::left << std::setw(12) << "Algorithm" 
       << std::left << std::setw(15) << "Best Loss" 
       << std::left << std::setw(15) << "Time (ms)" 
       << std::left << std::setw(16) << "V_WM (Class 0)" 
       << std::left << std::setw(16) << "V_GM (Class 1)" 
       << std::left << std::setw(16) << "V_CSF (Class 2)" << "\n";
    ss << "-----------------------------------------------------------------------------------------\n";

    for (const auto& res : results) {
        ss << std::left << std::setw(12) << res.algorithmName
           << std::left << std::setw(15) << std::fixed << std::setprecision(6) << res.bestLoss
           << std::left << std::setw(15) << std::fixed << std::setprecision(2) << res.executionTimeMs
           << std::left << std::setw(16) << std::fixed << std::setprecision(4) << res.clusterCenters[0]
           << std::left << std::setw(16) << std::fixed << std::setprecision(4) << res.clusterCenters[1]
           << std::left << std::setw(16) << std::fixed << std::setprecision(4) << res.clusterCenters[2] << "\n";
    }
    ss << "=========================================================================================\n\n";

    std::string summaryStr = ss.str();
    std::cout << summaryStr;

    // --- Save Results to File ---
    std::ofstream outFile("benchmark_results.txt");
    if (outFile.is_open()) {
        outFile << summaryStr;
        outFile.close();
        std::cout << "[+] Results successfully saved to benchmark_results.txt\n";
    } else {
        std::cerr << "[-] Error: Could not save results to benchmark_results.txt\n";
    }

    std::cout << "[+] Initial cluster center optimization phase successfully completed for all 5 algorithms.\n";
    return 0;
}
