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
 * @brief The dropout of neural networks: it drops random values during the training, and scales the
 * others up.
 *
 * Which values a forward pass dropped stands in a mask, and the backward pass takes the same mask:
 *
 *   struct dropout_settings settings = {.most_rows = 64, .features = 32, .rate = 0.1};
 *   struct dropout_mask *mask = NULL;
 *   enum dropout_status status = dropout_mask_create(&settings, &mask);
 *   ...
 *   struct dropout_forward_pass forward = {
 *     .input = values,
 *     .output = values,
 *     .row_count = 64,
 *     .uniform = prng_uniform,
 *     .context = &generator,
 *   };
 *   status = dropout_forward(mask, &forward);
 *   ...
 *   struct dropout_backward_pass backward = {
 *     .d_output = gradient,
 *     .d_input = gradient,
 *     .row_count = 64,
 *   };
 *   status = dropout_backward(mask, &backward);
 *   ...
 *   dropout_mask_destroy(&mask);
 *
 * An evaluation drops nothing: the program hands its values on as they are, and calls nothing here.
 * So it can stand between the two passes of a training, and the gradient stays right.
 *
 * It follows section 4 of Srivastava et al., with the scaling of their section 10. A transformer
 * uses it as section 5.4 of Vaswani et al. says. Each value has its own random number u[i]. With
 * the rate, the probability to drop a value:
 *
 * Formula: y[i] = x[i] * (1 / (1 - rate))   when u[i] >= rate: the value is kept
 * Formula: y[i] = 0.0                       when u[i] < rate: the value is dropped
 *
 * So the expected value of each y[i] is x[i], up to the rounding of the factor: for a rate of 2^-54
 * or less, the factor is exactly 1. It is calculated once for all values, and the last digit of
 * y[i] can differ from that of x[i] / (1 - rate).
 *
 * The output is linear in the input. So the gradient goes the same way: that of a kept value is
 * multiplied by the same factor, and that of a dropped one is 0.0.
 *
 * A dropped value gives 0.0 also when it is NaN or infinite. A kept one gives what the formula
 * gives: NaN stays NaN, and a value above about DBL_MAX * (1 - rate) becomes infinite. The factor
 * is rounded, so the last value that stays finite can be a number or two beside this border.
 *
 * Several threads can work at the same time, each with a mask of its own.
 *
 * @see https://jmlr.org/papers/v15/srivastava14a.html
 *   Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I. and Salakhutdinov, R. (2014).
 *   Dropout: A Simple Way to Prevent Neural Networks from Overfitting. Journal of Machine Learning
 *   Research, 15 (56), 1929-1958.
 * @see https://arxiv.org/abs/1706.03762
 *   Vaswani, A. et al. (2017). Attention Is All You Need.
 */

#ifndef DROPOUT_H
#define DROPOUT_H

#include <stddef.h>
#include <prng.h>
#include "dropout_status_codes.h"

/**
 * What a mask is made for.
 */
struct dropout_settings {

  /**
   * The most rows that a pass can have, at least 1.
   *
   * @var size_t most_rows.
   */
  size_t most_rows;

  /**
   * How many values a row has, at least 1. Each one is dropped or kept for itself.
   *
   * @var size_t features.
   */
  size_t features;

  /**
   * The probability to drop a value: at least 0 and less than 1. With 1, the factor would divide by
   * 0. With 0, nothing is dropped.
   *
   * @var double rate.
   */
  double rate;
};

/**
 * Which values the latest forward pass with this mask has kept.
 *
 * That is the vector r of section 4 of Srivastava et al., with one entry for each value. Their p is
 * the probability to keep a value, so it is 1 - rate here. Their section 4 multiplies the weights
 * by p after the training. Section 10 names the other way, which is this one: 1 / p during the
 * training, and nothing after it. It is often called inverted dropout.
 *
 * dropout_mask_create() asks for all memory, so no pass needs any.
 *
 * @see https://jmlr.org/papers/v15/srivastava14a.html
 *   Srivastava et al., 2014, sections 4 and 10.
 */
struct dropout_mask;

/**
 * Create a mask. No forward pass was made with it yet.
 *
 * A model has one mask for each place where it drops values.
 *
 * @param const struct dropout_settings *settings
 *   The size of the passes, and the rate.
 * @param struct dropout_mask **mask_out
 *   Receives the mask, which dropout_mask_destroy() frees, or NULL after a refusal.
 *
 * @return enum dropout_status
 *   DROPOUT_OK, or why there is no mask: DROPOUT_BAD_ARGUMENT for a NULL pointer and for a size of
 *   0, DROPOUT_BAD_RATE, DROPOUT_TOO_LARGE, or DROPOUT_NO_MEMORY.
 */
enum dropout_status dropout_mask_create(const struct dropout_settings *settings, struct dropout_mask **mask_out);

/**
 * Free a mask, and set the pointer of the program to NULL.
 *
 * @param struct dropout_mask **mask
 *   The address of the pointer. NULL is allowed, and so is a pointer that is NULL: nothing happens
 *   then.
 */
void dropout_mask_destroy(struct dropout_mask **mask);

/**
 * What a forward pass needs. The arrays have their values row after row.
 */
struct dropout_forward_pass {

  /**
   * The input: row_count rows with as many values as the settings say.
   *
   * @var const double *input.
   */
  const double *input;

  /**
   * Receives the output, as many values as the input. The input's own array is fine.
   *
   * @var double *output.
   */
  double *output;

  /**
   * How many rows there are, at least 1 and at most the most_rows of the settings.
   *
   * @var size_t row_count.
   */
  size_t row_count;

  /**
   * The generator of the program, which gives numbers of 0 or more and less than 1. prng_uniform()
   * of libprng is one. It may be NULL with a rate of 0 only.
   *
   * @var prng_uniform_function uniform.
   */
  prng_uniform_function uniform;

  /**
   * What the generator gets. It may be NULL when the generator needs nothing.
   *
   * @var void *context.
   */
  void *context;
};

/**
 * Do the forward pass of a training: drop random values, and scale the others up.
 *
 * It draws one number for each value, in their order, before it writes the first result. So the
 * same numbers give the same output. With a rate of 0 it draws nothing, and the output is the
 * input.
 *
 * The mask forgets the forward pass before. After a refusal it has none.
 *
 * @param struct dropout_mask *mask
 *   Receives which values were kept.
 * @param const struct dropout_forward_pass *pass
 *   The arrays and the generator.
 *
 * @return enum dropout_status
 *   DROPOUT_OK, DROPOUT_BAD_ARGUMENT, DROPOUT_TOO_LARGE, or DROPOUT_CALLBACK_FAILED. The generator
 *   isn't asked again after a wrong number, and those before it are used up. The other refusals
 *   draw nothing.
 *
 * @see dropout_backward()
 */
enum dropout_status dropout_forward(struct dropout_mask *mask, const struct dropout_forward_pass *pass);

/**
 * The arrays of a backward pass, with their values row after row.
 */
struct dropout_backward_pass {

  /**
   * The gradient of the loss with respect to the output of the forward pass.
   *
   * @var const double *d_output.
   */
  const double *d_output;

  /**
   * Receives the gradient of the loss with respect to the input. The array of d_output is fine.
   *
   * @var double *d_input.
   */
  double *d_input;

  /**
   * How many rows there are: as many as in the forward pass.
   *
   * @var size_t row_count.
   */
  size_t row_count;
};

/**
 * Send the gradient of the loss back, for the latest forward pass with this mask. Several backward
 * passes can follow one forward pass.
 *
 * @param const struct dropout_mask *mask
 *   The mask that the forward pass had.
 * @param const struct dropout_backward_pass *pass
 *   The arrays.
 *
 * @return enum dropout_status
 *   DROPOUT_OK, DROPOUT_BAD_ARGUMENT, DROPOUT_NO_FORWARD_PASS, or DROPOUT_WRONG_FORM for another
 *   number of rows.
 */
enum dropout_status dropout_backward(const struct dropout_mask *mask, const struct dropout_backward_pass *pass);

#endif // DROPOUT_H
