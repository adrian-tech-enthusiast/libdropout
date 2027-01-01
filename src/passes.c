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
 * @file passes.c
 * @brief The forward and the backward pass.
 */

#include <stdbool.h>
#include <stddef.h>
#include <allocator_overlap.h>
#include <num.h>
#include "../include/dropout.h"
#include "mask.h"

/**
 * Tell whether a pass can read one array and write the other: they are the same one, or they share
 * no memory.
 *
 * @param const double *values
 *   What it reads, or NULL.
 * @param const double *results
 *   Where it writes, or NULL.
 * @param size_t count
 *   How many numbers each of them has.
 *
 * @return bool
 *   true when it can; otherwise false.
 */
static bool are_arrays_allowed(const double *values, const double *results, size_t count) {
  if (values == NULL || results == NULL) {
    return false;
  }
  size_t size = count * sizeof(*values);
  return values == results || !allocator_are_overlapping(values, size, results, size);
}

/**
 * Tell whether a forward pass can be done.
 *
 * @param const struct dropout_mask *mask
 *   The mask.
 * @param const struct dropout_forward_pass *pass
 *   The pass.
 *
 * @return enum dropout_status
 *   DROPOUT_OK, or what is wrong with it.
 */
static enum dropout_status check_forward_pass(const struct dropout_mask *mask, const struct dropout_forward_pass *pass) {
  if (pass->row_count == 0 || (pass->uniform == NULL && mask->settings.rate > 0.0)) {
    return DROPOUT_BAD_ARGUMENT;
  }
  if (pass->row_count > mask->settings.most_rows) {
    return DROPOUT_TOO_LARGE;
  }
  size_t count = pass->row_count * mask->settings.features;
  return are_arrays_allowed(pass->input, pass->output, count) ? DROPOUT_OK : DROPOUT_BAD_ARGUMENT;
}

/**
 * Draw for each value whether it is kept.
 *
 * @param struct dropout_mask *mask
 *   Receives the answers.
 * @param const struct dropout_forward_pass *pass
 *   The generator and the number of rows.
 *
 * @return enum dropout_status
 *   DROPOUT_OK, or DROPOUT_CALLBACK_FAILED for a number outside of [0, 1).
 */
static enum dropout_status draw_mask(struct dropout_mask *mask, const struct dropout_forward_pass *pass) {
  size_t count = pass->row_count * mask->settings.features;
  for (size_t i = 0; i < count; i++) {
    double draw = pass->uniform(pass->context);
    if (!num_is_probability_below_one(draw)) {
      return DROPOUT_CALLBACK_FAILED;
    }
    mask->kept[i] = (draw >= mask->settings.rate) ? 1 : 0;
  }
  return DROPOUT_OK;
}

/**
 * Write the results of a pass: a kept value times the factor, and 0 for a dropped one.
 *
 * @param const struct dropout_mask *mask
 *   The mask.
 * @param const double *values
 *   The values.
 * @param double *results
 *   Receives the results. It may be the array of the values.
 * @param size_t count
 *   How many there are.
 */
static void scale_kept_values(const struct dropout_mask *mask, const double *values, double *results, size_t count) {
  if (mask->settings.rate <= 0.0) {
    num_copy(values, results, count);
    return;
  }
  double scale = 1.0 / (1.0 - mask->settings.rate);
  for (size_t i = 0; i < count; i++) {
    double value = values[i];

    // Not a product with the mask: 0 times infinity is NaN, and a dropped value is 0.
    double kept = (mask->kept[i] != 0) ? value : 0.0;
    results[i] = kept * scale;
  }
}

/** {@inheritdoc} */
enum dropout_status dropout_forward(struct dropout_mask *mask, const struct dropout_forward_pass *pass) {
  if (mask == NULL) {
    return DROPOUT_BAD_ARGUMENT;
  }

  // Each refusal leaves this behind, so no backward pass can follow the pass before.
  mask->row_count = 0;
  if (pass == NULL) {
    return DROPOUT_BAD_ARGUMENT;
  }
  enum dropout_status status = check_forward_pass(mask, pass);
  if (status == DROPOUT_OK && mask->settings.rate > 0.0) {
    status = draw_mask(mask, pass);
  }
  if (status != DROPOUT_OK) {
    return status;
  }
  scale_kept_values(mask, pass->input, pass->output, pass->row_count * mask->settings.features);
  mask->row_count = pass->row_count;
  return DROPOUT_OK;
}

/** {@inheritdoc} */
enum dropout_status dropout_backward(const struct dropout_mask *mask, const struct dropout_backward_pass *pass) {
  if (mask == NULL || pass == NULL) {
    return DROPOUT_BAD_ARGUMENT;
  }
  if (mask->row_count == 0) {
    return DROPOUT_NO_FORWARD_PASS;
  }
  if (pass->row_count != mask->row_count) {
    return DROPOUT_WRONG_FORM;
  }
  size_t count = pass->row_count * mask->settings.features;
  if (!are_arrays_allowed(pass->d_output, pass->d_input, count)) {
    return DROPOUT_BAD_ARGUMENT;
  }
  scale_kept_values(mask, pass->d_output, pass->d_input, count);
  return DROPOUT_OK;
}
