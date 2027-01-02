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
 * @file status_codes.c
 * @brief The sentence for each answer.
 */

#include "../include/dropout_status_codes.h"

/** {@inheritdoc} */
const char* dropout_status_text(enum dropout_status status) {
  switch (status) {
    case DROPOUT_OK:
      return "It worked.";
    case DROPOUT_BAD_ARGUMENT:
      return "The call is wrong: a pointer is NULL, a count is 0, or two arrays share memory.";
    case DROPOUT_NO_MEMORY:
      return "There is not enough memory.";
    case DROPOUT_BAD_RATE:
      return "The rate isn't at least 0 and less than 1.";
    case DROPOUT_TOO_LARGE:
      return "A count is too large: the pass has more rows than the mask has room for, or no array can have so many numbers.";
    case DROPOUT_CALLBACK_FAILED:
      return "The generator gave a number that isn't 0 or more and less than 1.";
    case DROPOUT_NO_FORWARD_PASS:
      return "There is no forward pass with this mask to follow.";
    case DROPOUT_WRONG_FORM:
      return "The backward pass has another number of rows than the forward pass.";
    default:
      return "This number is no status of libdropout.";
  }
}
