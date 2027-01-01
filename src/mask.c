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
 * @file mask.c
 * @brief The life of a mask.
 */

#include <float.h>
#include <stddef.h>
#include <stdint.h>
#include <allocator.h>
#include <num.h>
#include "../include/dropout.h"
#include "mask.h"

/**
 * What the library assumes about the machine. A compiler that has it otherwise stops here with the
 * message.
 */
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "libdropout needs the usual double of 64 bits (IEEE 754): its results depend on how that rounds");

/**
 * The most numbers that an array can have.
 */
#define MOST_VALUES (SIZE_MAX / sizeof(double))

/**
 * Tell whether a mask can have these settings.
 *
 * @param const struct dropout_settings *settings
 *   The settings, or NULL.
 *
 * @return enum dropout_status
 *   DROPOUT_OK, or what is wrong with them.
 */
static enum dropout_status check_settings(const struct dropout_settings *settings) {
  if (settings == NULL || settings->most_rows == 0 || settings->features == 0) {
    return DROPOUT_BAD_ARGUMENT;
  }
  if (!num_is_probability_below_one(settings->rate)) {
    return DROPOUT_BAD_RATE;
  }

  // It divides, because the product could wrap around.
  return (settings->most_rows <= MOST_VALUES / settings->features) ? DROPOUT_OK : DROPOUT_TOO_LARGE;
}

/**
 * Allocate a mask that no forward pass has used yet.
 *
 * @param const struct dropout_settings *settings
 *   The settings, which check_settings() has taken.
 *
 * @return struct dropout_mask*
 *   The mask, which dropout_mask_destroy() frees. NULL when there is no memory.
 */
static struct dropout_mask* allocate_mask(const struct dropout_settings *settings) {
  struct dropout_mask *mask = allocator_allocate_zeroed(1, sizeof(*mask));
  if (mask == NULL) {
    return NULL;
  }
  mask->settings = *settings;
  mask->kept = allocator_allocate_zeroed(settings->most_rows * settings->features, sizeof(*mask->kept));
  if (mask->kept == NULL) {
    dropout_mask_destroy(&mask);
  }
  return mask;
}

/** {@inheritdoc} */
enum dropout_status dropout_mask_create(const struct dropout_settings *settings, struct dropout_mask **mask_out) {
  if (mask_out == NULL) {
    return DROPOUT_BAD_ARGUMENT;
  }
  *mask_out = NULL;
  enum dropout_status status = check_settings(settings);
  if (status != DROPOUT_OK) {
    return status;
  }
  *mask_out = allocate_mask(settings);
  return (*mask_out == NULL) ? DROPOUT_NO_MEMORY : DROPOUT_OK;
}

/** {@inheritdoc} */
void dropout_mask_destroy(struct dropout_mask **mask) {
  if (mask == NULL || *mask == NULL) {
    return;
  }
  allocator_free((*mask)->kept);
  allocator_free(*mask);
  *mask = NULL;
}
