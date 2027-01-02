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
 * @file status_unit_tests.c
 * @brief The tests of the sentences for the statuses.
 */

#include <stddef.h>
#include <test.h>
#include "../include/dropout_status_codes.h"
#include "status_unit_tests.h"

/**
 * A status and its sentence.
 */
struct status_test {

  /**
   * What it is, for the line of the check.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The status.
   *
   * @var enum dropout_status status.
   */
  enum dropout_status status;

  /**
   * Its sentence.
   *
   * @var const char *expected.
   */
  const char *expected;
};

/**
 * Every status, and the numbers right before and behind them, which are none.
 */
static const struct status_test status_tests[] = {
  {"the sentence for DROPOUT_OK", DROPOUT_OK, "It worked."},
  {"the sentence for DROPOUT_BAD_ARGUMENT", DROPOUT_BAD_ARGUMENT, "The call is wrong: a pointer is NULL, a count is 0, or two arrays share memory."},
  {"the sentence for DROPOUT_NO_MEMORY", DROPOUT_NO_MEMORY, "There is not enough memory."},
  {"the sentence for DROPOUT_BAD_RATE", DROPOUT_BAD_RATE, "The rate isn't at least 0 and less than 1."},
  {"the sentence for DROPOUT_TOO_LARGE", DROPOUT_TOO_LARGE, "A count is too large: the pass has more rows than the mask has room for, or no array can have so many numbers."},
  {"the sentence for DROPOUT_CALLBACK_FAILED", DROPOUT_CALLBACK_FAILED, "The generator gave a number that isn't 0 or more and less than 1."},
  {"the sentence for DROPOUT_NO_FORWARD_PASS", DROPOUT_NO_FORWARD_PASS, "There is no forward pass with this mask to follow."},
  {"the sentence for DROPOUT_WRONG_FORM", DROPOUT_WRONG_FORM, "The backward pass has another number of rows than the forward pass."},
  {"the sentence for the number behind them", (enum dropout_status)(DROPOUT_WRONG_FORM + 1), "This number is no status of libdropout."},
  {"the sentence for the number before them", (enum dropout_status)-1, "This number is no status of libdropout."},
};

/** {@inheritdoc} */
size_t run_status_unit_tests(void) {
  size_t failure_count = 0;
  for (size_t i = 0; i < sizeof(status_tests) / sizeof(status_tests[0]); i++) {
    const char *text = dropout_status_text(status_tests[i].status);
    failure_count += unit_test_text(status_tests[i].name, text, status_tests[i].expected);
  }
  return failure_count;
}
