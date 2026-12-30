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
 * @file refusal_unit_tests.c
 * @brief The tests of what the functions refuse, and what stays as it was then.
 */

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <test.h>
#include "../include/dropout.h"
#include "refusal_unit_tests.h"

/**
 * The number of features.
 */
#define FEATURES 3

/**
 * The room for the name of a check.
 */
#define NAME_SIZE 120

/**
 * The input, and the gradient of the output.
 */
static const double values[FEATURES] = {1.0, 2.0, 3.0};

/**
 * What a call of dropout_create() asks for.
 */
struct creation {

  /**
   * What is particular to it.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The number of features.
   *
   * @var int features.
   */
  int features;

  /**
   * The rate.
   *
   * @var double rate.
   */
  double rate;

  /**
   * 1 when it is refused, otherwise 0.
   *
   * @var int is_refused.
   */
  int is_refused;
};

/**
 * The calls: both ends of each range, and NaN.
 */
static const struct creation creations[] = {
  {"1 feature", 1, 0.5, 0},
  {"0 features", 0, 0.5, 1},
  {"-1 features", -1, 0.5, 1},
  {"the smallest int of features", INT_MIN, 0.5, 1},
  {"a rate of 0", 2, 0.0, 0},
  {"a rate of -0.0", 2, -0.0, 0},
  {"a rate just below 0", 2, -0x1p-1074, 1},
  {"a rate just below 1", 2, 0x1.fffffffffffffp-1, 0},
  {"a rate of 1", 2, 1.0, 1},
  {"a rate of infinity", 2, INFINITY, 1},
  {"a rate of -infinity", 2, -INFINITY, 1},
  {"a rate of NaN", 2, NAN, 1},
};

/**
 * Check one call of dropout_create(), and what the dropout says about itself.
 *
 * @param const struct creation *test
 *   The call.
 *
 * @return int
 *   How many checks failed.
 */
static int check_creation(const struct creation *test) {
  struct dropout *dropout = dropout_create(test->features, test->rate);
  int is_refused = (dropout == NULL);
  int features = dropout_features(dropout);
  double rate = dropout_rate(dropout);
  dropout_destroy(dropout);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "dropout_create() with %s", test->name); // The room is enough for each name.
  int failure_count = unit_test_report(name, is_refused == test->is_refused, (test->is_refused != 0) ? "is refused" : "gives a dropout");
  int expected_features = (test->is_refused != 0) ? 0 : test->features;
  double expected_rate = (test->is_refused != 0) ? (double)NAN : test->rate;
  failure_count += unit_test_report(name, features == expected_features, "gives the right number of features");
  int is_rate_same = unit_test_is_same_number(rate, expected_rate);
  return failure_count + unit_test_report(name, is_rate_same != 0, "gives the right rate");
}

/**
 * A pass, with the arguments that can be wrong.
 *
 * @param struct dropout *dropout
 *   The dropout, or NULL.
 * @param const double *input
 *   The array that is read, or NULL.
 * @param double *output
 *   The array that is written, or NULL.
 * @param struct unit_test_planned_numbers *draws
 *   The random numbers, or NULL for a call without a generator.
 *
 * @return int
 *   What the function returned.
 */
typedef int (*pass_function)(struct dropout *dropout, const double *input, double *output, struct unit_test_planned_numbers *draws);

/**
 * Run a training.
 *
 * @param struct dropout *dropout
 *   The dropout, or NULL.
 * @param const double *input
 *   The array that is read, or NULL.
 * @param double *output
 *   The array that is written, or NULL.
 * @param struct unit_test_planned_numbers *draws
 *   The random numbers, or NULL for a call without a generator.
 *
 * @return int
 *   What the function returned.
 */
static int run_training(struct dropout *dropout, const double *input, double *output, struct unit_test_planned_numbers *draws) {
  if (draws == NULL) {
    return dropout_forward_training(dropout, input, output, NULL, NULL);
  }
  return dropout_forward_training(dropout, input, output, unit_test_next_number, draws);
}

/**
 * Run an evaluation.
 *
 * @param struct dropout *dropout
 *   The dropout, or NULL.
 * @param const double *input
 *   The array that is read, or NULL.
 * @param double *output
 *   The array that is written, or NULL.
 * @param struct unit_test_planned_numbers *draws
 *   Not used.
 *
 * @return int
 *   What the function returned.
 */
static int run_evaluation(struct dropout *dropout, const double *input, double *output, struct unit_test_planned_numbers *draws) {
  (void)draws;
  return dropout_forward_evaluation(dropout, input, output);
}

/**
 * Run a backward pass.
 *
 * @param struct dropout *dropout
 *   The dropout, or NULL.
 * @param const double *input
 *   The array that is read, or NULL.
 * @param double *output
 *   The array that is written, or NULL.
 * @param struct unit_test_planned_numbers *draws
 *   Not used.
 *
 * @return int
 *   What the function returned.
 */
static int run_backward(struct dropout *dropout, const double *input, double *output, struct unit_test_planned_numbers *draws) {
  (void)draws;
  return dropout_backward(dropout, input, output);
}

/**
 * What is wrong with a call.
 */
enum mistake {

  /**
   * There is no dropout.
   */
  MISTAKE_NO_DROPOUT,

  /**
   * There is no array to read.
   */
  MISTAKE_NO_INPUT,

  /**
   * There is no array to write.
   */
  MISTAKE_NO_OUTPUT,

  /**
   * There is no generator.
   */
  MISTAKE_NO_GENERATOR,

  /**
   * The array to write begins at the second value of the one to read.
   */
  MISTAKE_SHARED_ARRAYS,
};

/**
 * A call that is refused after a good training.
 */
struct refused_call {

  /**
   * What is called, and what is wrong.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The rate of the dropout.
   *
   * @var double rate.
   */
  double rate;

  /**
   * The pass.
   *
   * @var pass_function run.
   */
  pass_function run;

  /**
   * What is wrong with the call.
   *
   * @var enum mistake mistake.
   */
  enum mistake mistake;

  /**
   * What a backward pass after it returns: 0 when the training before the call is still the
   * latest forward pass, and 1 when there is none any more.
   *
   * @var int backward_status.
   */
  int backward_status;
};

/**
 * The calls. Only a refused forward pass of this dropout takes away the pass before.
 */
static const struct refused_call refused_calls[] = {
  {"a training without a dropout", 0.5, run_training, MISTAKE_NO_DROPOUT, 0},
  {"a training without an input", 0.5, run_training, MISTAKE_NO_INPUT, 1},
  {"a training without an output", 0.5, run_training, MISTAKE_NO_OUTPUT, 1},
  {"a training without a generator", 0.5, run_training, MISTAKE_NO_GENERATOR, 1},
  {"a training whose arrays share memory", 0.5, run_training, MISTAKE_SHARED_ARRAYS, 1},
  {"a training with a rate of 0 and without an input", 0.0, run_training, MISTAKE_NO_INPUT, 1},
  {"a training with a rate of 0 and without an output", 0.0, run_training, MISTAKE_NO_OUTPUT, 1},
  {"a training with a rate of 0 whose arrays share memory", 0.0, run_training, MISTAKE_SHARED_ARRAYS, 1},
  {"an evaluation without a dropout", 0.5, run_evaluation, MISTAKE_NO_DROPOUT, 0},
  {"an evaluation without an input", 0.5, run_evaluation, MISTAKE_NO_INPUT, 1},
  {"an evaluation without an output", 0.5, run_evaluation, MISTAKE_NO_OUTPUT, 1},
  {"an evaluation whose arrays share memory", 0.5, run_evaluation, MISTAKE_SHARED_ARRAYS, 1},
  {"a backward pass without a dropout", 0.5, run_backward, MISTAKE_NO_DROPOUT, 0},
  {"a backward pass without the gradient of the output", 0.5, run_backward, MISTAKE_NO_INPUT, 0},
  {"a backward pass without a place for the gradient", 0.5, run_backward, MISTAKE_NO_OUTPUT, 0},
  {"a backward pass whose arrays share memory", 0.5, run_backward, MISTAKE_SHARED_ARRAYS, 0},
};

/**
 * Make a call with its mistake.
 *
 * @param const struct refused_call *test
 *   The call.
 * @param struct dropout *dropout
 *   The dropout.
 * @param double *results
 *   The place for FEATURES + 1 numbers.
 * @param struct unit_test_planned_numbers *draws
 *   The random numbers.
 *
 * @return int
 *   What the function returned.
 */
static int make_call(const struct refused_call *test, struct dropout *dropout, double *results, struct unit_test_planned_numbers *draws) {
  if (test->mistake == MISTAKE_NO_DROPOUT) {
    return test->run(NULL, values, results, draws);
  }
  if (test->mistake == MISTAKE_NO_INPUT) {
    return test->run(dropout, NULL, results, draws);
  }
  if (test->mistake == MISTAKE_NO_OUTPUT) {
    return test->run(dropout, values, NULL, draws);
  }
  if (test->mistake == MISTAKE_NO_GENERATOR) {
    return test->run(dropout, values, results, NULL);
  }
  return test->run(dropout, results, results + 1, draws);
}

/**
 * Check that a refused call wrote and drew nothing, where it could: one without an output has no
 * place to write to, and only a training with a generator can draw.
 *
 * @param const struct refused_call *test
 *   The call.
 * @param const double *results
 *   The place for the results, which was marked before the call.
 * @param size_t draw_count
 *   How many numbers the call has drawn.
 *
 * @return int
 *   How many checks failed.
 */
static int check_no_trace(const struct refused_call *test, const double *results, size_t draw_count) {
  int failure_count = 0;
  if (test->mistake != MISTAKE_NO_OUTPUT) {
    size_t change_count = unit_test_count_changes(results, FEATURES + 1, sizeof(double));
    failure_count += unit_test_report(test->name, change_count == 0, "writes nothing");
  }
  if (test->run == run_training && test->mistake != MISTAKE_NO_GENERATOR) {
    failure_count += unit_test_report(test->name, draw_count == 0, "draws nothing");
  }
  return failure_count;
}

/**
 * Check one call: it is refused, writes and draws nothing, and leaves the right state behind.
 *
 * @param const struct refused_call *test
 *   The call.
 *
 * @return int
 *   How many checks failed.
 */
static int check_refused_call(const struct refused_call *test) {
  static const double draw = 0.75;
  struct unit_test_planned_numbers draws = {.numbers = &draw, .count = 1, .given_count = 0};
  struct dropout *dropout = dropout_create(FEATURES, test->rate);
  double output[FEATURES];
  int first_status = run_training(dropout, values, output, &draws);
  draws.given_count = 0;
  double results[FEATURES + 1];
  unit_test_mark_values(results, FEATURES + 1, sizeof(double));
  int status = make_call(test, dropout, results, &draws);
  int failure_count = unit_test_report(test->name, first_status == 0 && status == 1, "is refused");
  failure_count += check_no_trace(test, results, draws.given_count);
  int backward_status = dropout_backward(dropout, values, output);
  failure_count += unit_test_report(test->name, backward_status == test->backward_status, (test->backward_status == 0) ? "leaves the pass before it" : "leaves no pass behind");
  status = run_training(dropout, values, output, &draws);
  status += dropout_backward(dropout, values, output);
  dropout_destroy(dropout);
  return failure_count + unit_test_report(test->name, status == 0, "can be followed by a good training");
}

/**
 * Check that a backward pass before any forward pass is refused.
 *
 * @return int
 *   How many checks failed.
 */
static int check_missing_forward_pass(void) {
  struct dropout *dropout = dropout_create(FEATURES, 0.5);
  double results[FEATURES];
  unit_test_mark_values(results, FEATURES, sizeof(double));
  int status = dropout_backward(dropout, values, results);
  dropout_destroy(dropout);
  size_t change_count = unit_test_count_changes(results, FEATURES, sizeof(double));
  return unit_test_report("dropout_backward()", status == 1 && change_count == 0, "is refused before the first forward pass");
}

/**
 * Check what a wrong number of the generator does: the call is refused, nothing is written,
 * no further number is drawn, and no backward pass is possible.
 *
 * @param double number
 *   The number.
 * @param size_t place
 *   Its place among the draws.
 *
 * @return int
 *   How many checks failed.
 */
static int check_wrong_draw(double number, size_t place) {
  double draws[FEATURES] = {0.75, 0.25, 0.75};
  struct unit_test_planned_numbers planned = {.numbers = draws, .count = FEATURES, .given_count = 0};
  struct dropout *dropout = dropout_create(FEATURES, 0.5);
  double output[FEATURES];
  int status = dropout_forward_training(dropout, values, output, unit_test_next_number, &planned);
  draws[place] = number;
  planned.given_count = 0;
  double results[FEATURES];
  unit_test_mark_values(results, FEATURES, sizeof(double));
  int wrong_status = dropout_forward_training(dropout, values, results, unit_test_next_number, &planned);
  int backward_status = dropout_backward(dropout, values, output);
  dropout_destroy(dropout);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "draw %zu of %g", place + 1, number); // The room is enough for each number.
  int failure_count = unit_test_report(name, status == 0 && wrong_status == 1, "is refused");
  size_t change_count = unit_test_count_changes(results, FEATURES, sizeof(double));
  failure_count += unit_test_report(name, change_count == 0, "writes nothing");
  failure_count += unit_test_report(name, planned.given_count == place + 1, "is the last one");
  return failure_count + unit_test_report(name, backward_status == 1, "leaves no pass behind");
}

/** {@inheritdoc} */
int run_refusal_unit_tests(void) {
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(creations) / sizeof(creations[0]); i++) {
    failure_count += check_creation(&creations[i]);
  }
  for (size_t i = 0; i < sizeof(refused_calls) / sizeof(refused_calls[0]); i++) {
    failure_count += check_refused_call(&refused_calls[i]);
  }
  failure_count += check_missing_forward_pass();
  static const double wrong_numbers[] = {1.0, -0x1p-1074, INFINITY, -INFINITY, NAN};
  for (size_t i = 0; i < sizeof(wrong_numbers) / sizeof(wrong_numbers[0]); i++) {
    for (size_t place = 0; place < FEATURES; place++) {
      failure_count += check_wrong_draw(wrong_numbers[i], place);
    }
  }
  dropout_destroy(NULL);
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
