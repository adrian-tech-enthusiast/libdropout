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
 * @file dropout_status_codes.h
 * @brief Every answer that the functions of libdropout give, and the sentence for each.
 */

#ifndef DROPOUT_STATUS_CODES_H
#define DROPOUT_STATUS_CODES_H

/**
 * What a call did, or why it refused. Compare it with a name:
 *
 *   if (dropout_forward(mask, &pass) != DROPOUT_OK) { ... }
 *
 * After every answer but DROPOUT_OK, the arrays of the caller are as they were.
 */
enum dropout_status {

  /**
   * It is done.
   */
  DROPOUT_OK = 0,

  /**
   * A pointer is NULL where one is needed, a count is 0, or two arrays share a part of their
   * memory.
   */
  DROPOUT_BAD_ARGUMENT = 1,

  /**
   * There is not enough memory.
   */
  DROPOUT_NO_MEMORY = 2,

  /**
   * The rate isn't at least 0 and less than 1.
   */
  DROPOUT_BAD_RATE = 3,

  /**
   * The pass has more rows than the mask has room for, or no array can have so many numbers: it has
   * PTRDIFF_MAX bytes at most. A count that went below 0 is one of these.
   */
  DROPOUT_TOO_LARGE = 4,

  /**
   * The generator of the program gave a number that isn't in [0, 1).
   */
  DROPOUT_CALLBACK_FAILED = 5,

  /**
   * There is no forward pass that the backward pass could follow: none was made with this mask, or
   * the latest one was refused.
   */
  DROPOUT_NO_FORWARD_PASS = 6,

  /**
   * The backward pass has another number of rows than the forward pass.
   */
  DROPOUT_WRONG_FORM = 7,
};

/**
 * Give the sentence for a status.
 *
 * @param enum dropout_status status
 *   The status.
 *
 * @return const char*
 *   A short English sentence, which stays valid. It is never NULL, also not for a number that is no
 *   status.
 */
const char* dropout_status_text(enum dropout_status status);

#endif // DROPOUT_STATUS_CODES_H
