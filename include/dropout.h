/*
  +----------------------------------------------------------------------+
  | Copyright 2026 Adrián Morelos                                        |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file dropout.h
 * @brief The dropout layer of neural networks: it drops random values during
 * the training, and scales the others up.
 *
 * A program creates a dropout, sends the values forward, in the training or in the evaluation, and
 * the gradient back. dropout_backward() follows the latest forward pass, whichever that was.
 *
 * It follows section 4 of Srivastava et al., with the scaling of their section
 * 10. A transformer uses it as section 5.4 of Vaswani et al. says.
 *
 * In the training, each value has its own random number u_i. With the rate, the
 * probability to drop a value:
 *
 * Formula: y_i = x_i * (1 / (1 - rate))   when u_i >= rate: the value is kept
 * Formula: y_i = 0.0                      when u_i < rate: the value is dropped
 *
 * So the expected value of each y_i is x_i, up to the rounding of the factor: for a rate of 2^-54
 * or less, the factor is exactly 1. It is calculated once for all values, and the last digit of
 * y_i can differ from that of x_i / (1 - rate).
 *
 * In the evaluation, and with a rate of 0, nothing is dropped and nothing is drawn:
 *
 * Formula: y_i = x_i
 *
 * The output is linear in the input. So the gradient goes the same way: that of a kept
 * value is multiplied by the same factor, and that of a dropped one is 0.0.
 *
 * A dropped value gives 0.0 also when it is NaN or infinite. A kept one gives what the
 * formula gives: NaN stays NaN, and a value above about DBL_MAX * (1 - rate) becomes infinite.
 * The factor is rounded, so the last value that stays finite can be a number or two beside this
 * border.
 *
 * A function that returns a status gives 0 when it did its work, and 1 when it refuses the
 * call: a pointer is NULL where one is needed, two arrays of the call share memory, or a
 * reason that stands at the function. It writes nothing into an array then. One case of
 * shared memory is no mistake: the result can be the array of the values itself. And without
 * a generator, only a training with a rate above 0 is refused.
 *
 * Each thread needs a dropout of its own: every forward pass writes into it what it did, also
 * that of the evaluation. dropout_backward() only reads it.
 *
 * @see https://jmlr.org/papers/v15/srivastava14a.html
 *   Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I. and Salakhutdinov,
 *   R. (2014). Dropout: A Simple Way to Prevent Neural Networks from
 *   Overfitting. Journal of Machine Learning Research, 15 (56), 1929-1958.
 * @see https://arxiv.org/abs/1706.03762
 *   Vaswani, A. et al. (2017). Attention Is All You Need.
 */

#ifndef DROPOUT_H
#define DROPOUT_H

/**
 * A dropout: its number of features, its rate, and what its latest forward pass dropped.
 *
 * That is the vector r of section 4 of Srivastava et al., one value per feature. Their p is
 * the probability to keep a value, so it is 1 - rate here. Their section 4 multiplies the
 * weights by p after the training. Section 10 names the other way, which is this one: 1 / p
 * during the training, and nothing after it. It is often called inverted dropout.
 *
 * dropout_create() asks for all memory, so no pass needs any.
 *
 * @see https://jmlr.org/papers/v15/srivastava14a.html
 *   Srivastava et al., 2014, sections 4 and 10.
 */
struct dropout;

/**
 * A generator of random numbers, for dropout_forward_training(): each call gives the next number,
 * in [0, 1).
 *
 * @param void *state
 *   The state of the generator, which the program owns.
 *
 * @return double
 *   The number.
 */
typedef double (*dropout_uniform_function)(void *state);

/**
 * Create a new dropout.
 *
 * @param int features
 *   The number of values of a pass. Each one is dropped or kept for itself, so a pass over
 *   several rows needs rows * features here.
 * @param double rate
 *   The probability to drop a value, in [0, 1). A rate of 1 would divide by 0.
 *
 * @return struct dropout*
 *   The new dropout, which dropout_destroy() frees. NULL for fewer than one
 *   feature, for a rate outside of [0, 1), or when the memory is missing.
 */
struct dropout* dropout_create(int features, double rate);

/**
 * Free a dropout.
 *
 * @param struct dropout *dropout
 *   The dropout. NULL does nothing.
 */
void dropout_destroy(struct dropout *dropout);

/**
 * Give the number of features.
 *
 * @param const struct dropout *dropout
 *   The dropout.
 *
 * @return int
 *   The number of features; 0 without a dropout.
 */
int dropout_features(const struct dropout *dropout);

/**
 * Give the rate.
 *
 * @param const struct dropout *dropout
 *   The dropout.
 *
 * @return double
 *   The probability to drop a value; NaN without a dropout, because 0 is a rate.
 */
double dropout_rate(const struct dropout *dropout);

/**
 * Do the forward pass of the training: drop random values, and scale the others up.
 *
 * It draws one number per feature, in their order, and before it writes the first value. So
 * the same numbers give the same output. With a rate of 0 it draws nothing.
 *
 * After a refused call there is no forward pass for dropout_backward(). A call that is refused
 * for a missing pointer or for its arrays draws nothing, so it can be repeated with the same
 * numbers. A wrong number shows only when it is drawn, and those before it are used up then.
 *
 * @param struct dropout *dropout
 *   The dropout. It remembers which values were dropped.
 * @param const double *input
 *   The input, one value per feature.
 * @param double *output
 *   The place for the output, one value per feature. The input's own array is allowed.
 * @param dropout_uniform_function uniform
 *   The caller's generator, which gives numbers in [0, 1), such as rand() / (RAND_MAX + 1.0).
 *   Without the + 1.0, it gives 1 now and then. NULL is allowed with a rate of 0 only.
 * @param void *state
 *   The state of the generator, which gets it with each call. The library doesn't look at
 *   it, so NULL is allowed.
 *
 * @return int
 *   0 on success; 1 when the call is refused, also because the generator gave a number
 *   outside of [0, 1) or NaN. The generator isn't asked again then.
 *
 * @see dropout_backward()
 */
int dropout_forward_training(struct dropout *dropout, const double *input, double *output, dropout_uniform_function uniform, void *state);

/**
 * Do the forward pass of the evaluation: hand the input on as it is.
 *
 * After a refused call there is no forward pass for dropout_backward().
 *
 * @param struct dropout *dropout
 *   The dropout. It remembers that nothing was dropped.
 * @param const double *input
 *   The input, one value per feature.
 * @param double *output
 *   The place for the output, one value per feature. The input's own array is allowed.
 *
 * @return int
 *   0 on success; 1 when the call is refused.
 *
 * @see dropout_backward()
 */
int dropout_forward_evaluation(struct dropout *dropout, const double *input, double *output);

/**
 * Do the backward pass: calculate the gradient of the input.
 *
 * It belongs to the latest forward pass, whichever that was. So a program that evaluates
 * between the two passes of a training step gets the gradient of the evaluation. Several
 * backward passes after one forward pass are allowed.
 *
 * @param const struct dropout *dropout
 *   The dropout.
 * @param const double *d_output
 *   The gradient of the loss with respect to the output, one value per feature.
 * @param double *d_input
 *   The place for the gradient with respect to the input, one value per feature. The array
 *   of d_output is allowed.
 *
 * @return int
 *   0 on success; 1 when the call is refused, also because there was no forward pass, or
 *   the latest one was refused.
 */
int dropout_backward(const struct dropout *dropout, const double *d_output, double *d_input);

#endif // DROPOUT_H
