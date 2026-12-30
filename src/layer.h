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
 * @file layer.h
 * @brief What a dropout holds: its size, its rate, the mask of its latest training pass, and the
 *   mark of its latest forward pass.
 *
 * The mark tells dropout_backward() which way the values went, so that their gradient goes the same
 * way. Each forward pass takes the old mark away first, and sets a new one when it is done. So
 * after a refused pass, or without one, there is nothing that a backward pass could follow.
 *
 * Only the library itself sees it.
 */

#ifndef LAYER_H
#define LAYER_H

/**
 * What the latest forward pass did, which the backward pass follows.
 */
enum latest_pass {

  /**
   * There was none, or it was refused.
   */
  LATEST_PASS_MISSING = 0,

  /**
   * It handed its input on as it was.
   */
  LATEST_PASS_UNCHANGED,

  /**
   * It dropped the values that the mask doesn't keep.
   */
  LATEST_PASS_MASKED,
};

/**
 * A dropout.
 */
struct dropout {

  /**
   * The number of values of a pass.
   *
   * @var int features.
   */
  int features;

  /**
   * The probability to drop a value, in [0, 1).
   *
   * @var double rate.
   */
  double rate;

  /**
   * What the latest forward pass did.
   *
   * @var enum latest_pass latest_pass.
   */
  enum latest_pass latest_pass;

  /**
   * One number per feature: 1 when the value is kept, 0 when it is dropped. Nothing is in it
   * before latest_pass is LATEST_PASS_MASKED.
   *
   * A byte is enough, and takes an eighth of the memory of a double.
   *
   * @var unsigned char *mask.
   */
  unsigned char *mask;
};

#endif // LAYER_H
