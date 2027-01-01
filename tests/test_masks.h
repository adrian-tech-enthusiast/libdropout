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
 * @file test_masks.h
 * @brief Masks and forward passes for the tests.
 */

#ifndef TEST_MASKS_H
#define TEST_MASKS_H

#include <stddef.h>
#include <test_numbers.h>
#include "../include/dropout.h"

/**
 * The room for the name of a check.
 */
#define NAME_SIZE 120

/**
 * Create a mask for a test.
 *
 * @param size_t most_rows
 *   The most rows of a pass.
 * @param size_t features
 *   The number of values in a row.
 * @param double rate
 *   The rate.
 *
 * @return struct dropout_mask*
 *   The mask, which dropout_mask_destroy() frees. NULL when there is none, and a failed check says
 *   so.
 */
struct dropout_mask* create_test_mask(size_t most_rows, size_t features, double rate);

/**
 * Give a forward pass whose random numbers are planned.
 *
 * @param const double *input
 *   The input.
 * @param double *output
 *   The place for the output, which only the pass writes.
 * @param size_t row_count
 *   The number of rows.
 * @param struct unit_test_planned_numbers *draws
 *   The random numbers, which only the pass draws.
 *
 * @return struct dropout_forward_pass
 *   The pass.
 */
struct dropout_forward_pass plan_forward_pass(const double *input, double *output, size_t row_count, struct unit_test_planned_numbers *draws);

#endif // TEST_MASKS_H
