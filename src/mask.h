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
 * @file mask.h
 * @brief What a mask consists of.
 *
 * Only the library itself sees it.
 */

#ifndef MASK_H
#define MASK_H

#include <stddef.h>
#include "../include/dropout.h"

/**
 * A mask. It owns its array.
 */
struct dropout_mask {

  /**
   * The settings, which were checked.
   *
   * @var struct dropout_settings settings.
   */
  struct dropout_settings settings;

  /**
   * For each value of a pass, 1 when it was kept and 0 when it was dropped. A rate of 0 keeps all,
   * and doesn't write here.
   *
   * These are bytes and not bool, because gcc then works on several values at once: a backward pass
   * takes half the time.
   *
   * @var unsigned char *kept.
   */
  unsigned char *kept;

  /**
   * How many rows the latest forward pass had, or 0 when there is none.
   *
   * @var size_t row_count.
   */
  size_t row_count;
};

#endif // MASK_H
