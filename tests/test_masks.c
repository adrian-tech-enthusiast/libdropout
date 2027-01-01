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
 * @file test_masks.c
 * @brief Masks and forward passes for the tests.
 */

#include <stdbool.h>
#include <stddef.h>
#include <test.h>
#include <test_numbers.h>
#include "test_masks.h"

/** {@inheritdoc} */
struct dropout_mask* create_test_mask(size_t most_rows, size_t features, double rate) {
  const struct dropout_settings settings = {.most_rows = most_rows, .features = features, .rate = rate};
  struct dropout_mask *mask = NULL;
  enum dropout_status status = dropout_mask_create(&settings, &mask);
  if (status != DROPOUT_OK) {
    (void)unit_test_report("dropout_mask_create()", "gives a small mask", false); // The caller counts it: it gets no mask.
  }
  return mask;
}

/** {@inheritdoc} */
struct dropout_forward_pass plan_forward_pass(const double *input, double *output, size_t row_count, struct unit_test_planned_numbers *draws) {
  return (struct dropout_forward_pass){.input = input, .output = output, .row_count = row_count, .uniform = unit_test_next_number, .context = draws};
}
