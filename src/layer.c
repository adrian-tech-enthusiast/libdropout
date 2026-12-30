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
 * @file layer.c
 * @brief A dropout: its memory, and the way to its size and its rate.
 */

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <allocator.h>
#include <num.h>
#include "../include/dropout.h"
#include "layer.h"

/**
 * What the library assumes about the machine. A compiler that has it otherwise
 * stops here with the message.
 */
_Static_assert(INT_MAX == 2147483647, "libdropout needs an int of 32 bits: it counts the features");
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "libdropout needs the usual double of 64 bits (IEEE 754): its results depend on how that rounds");

/** {@inheritdoc} */
struct dropout* dropout_create(int features, double rate) {
  if (features <= 0 || !num_is_probability_below_one(rate)) {
    return NULL;
  }
  struct dropout *dropout = allocator_allocate(1, sizeof(*dropout));
  if (dropout == NULL) {
    return NULL;
  }

  // The allocator refuses a size that no size_t can hold.
  dropout->mask = allocator_allocate((size_t)features, sizeof(*dropout->mask));
  if (dropout->mask == NULL) {
    allocator_free(dropout);
    return NULL;
  }
  dropout->features = features;
  dropout->rate = rate;
  dropout->latest_pass = LATEST_PASS_MISSING;
  return dropout;
}

/** {@inheritdoc} */
void dropout_destroy(struct dropout *dropout) {
  if (dropout == NULL) {
    return;
  }
  allocator_free(dropout->mask);
  allocator_free(dropout);
}

/** {@inheritdoc} */
int dropout_features(const struct dropout *dropout) {
  if (dropout == NULL) {
    return 0;
  }
  return dropout->features;
}

/** {@inheritdoc} */
double dropout_rate(const struct dropout *dropout) {
  if (dropout == NULL) {
    return NAN;
  }
  return dropout->rate;
}
