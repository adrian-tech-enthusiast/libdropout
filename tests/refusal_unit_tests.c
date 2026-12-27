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
  int is_refused = dropout == NULL;
  int features = dropout_features(dropout);
  double rate = dropout_rate(dropout);
  dropout_destroy(dropout);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "dropout_create() with %s", test->name);  // The room is enough for each name.
  int failure_count = unit_test_report(name, is_refused == test->is_refused, (test->is_refused != 0) ? "is refused" : "gives a dropout");
  int expected_features = (test->is_refused != 0) ? 0 : test->features;
  double expected_rate = (test->is_refused != 0) ? (double)NAN : test->rate;
  failure_count += unit_test_report(name, features == expected_features, "gives the right number of features");
  int is_rate_same = unit_test_is_same_number(rate, expected_rate);
  return failure_count + unit_test_report(name, is_rate_same == 1, "gives the right rate");
}

/**
 * A pass, with the arguments that can be missing.
 *
 * @param struct dropout *dropout
 *   The dropout, or NULL.
 * @param const double *input
 *   The array that is read, or NULL.
 * @param double *output
 *   The array that is written, or NULL.
 *
 * @return int
 *   What the function returned.
 */
typedef int (*pass_function)(struct dropout *dropout, const double *input, double *output);

/**
 * Run a training whose draws keep every value.
 *
 * @param struct dropout *dropout
 *   The dropout, or NULL.
 * @param const double *input
 *   The array that is read, or NULL.
 * @param double *output
 *   The array that is written, or NULL.
 *
 * @return int
 *   What the function returned.
 */
static int run_training(struct dropout *dropout, const double *input, double *output) {
  static const double draw = 0.75;
  struct unit_test_planned_numbers planned = {.numbers = &draw, .count = 1, .given_count = 0};
  return dropout_forward_training(dropout, input, output, unit_test_next_number, &planned);
}

/**
 * Run a training without a generator.
 *
 * @param struct dropout *dropout
 *   The dropout, or NULL.
 * @param const double *input
 *   The array that is read, or NULL.
 * @param double *output
 *   The array that is written, or NULL.
 *
 * @return int
 *   What the function returned.
 */
static int run_training_without_generator(struct dropout *dropout, const double *input, double *output) {
  return dropout_forward_training(dropout, input, output, NULL, NULL);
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
 *
 * @return int
 *   What the function returned.
 */
static int run_backward(struct dropout *dropout, const double *input, double *output) {
  return dropout_backward(dropout, input, output);
}

/**
 * A call that is refused after a good training.
 */
struct refused_call {

  /**
   * What is called, and what is missing.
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
   * 1 when the call has a dropout, otherwise 0.
   *
   * @var int has_dropout.
   */
  int has_dropout;

  /**
   * 1 when it has the array that is read, otherwise 0.
   *
   * @var int has_input.
   */
  int has_input;

  /**
   * 1 when it has the array that is written, otherwise 0.
   *
   * @var int has_output.
   */
  int has_output;

  /**
   * 1 when a backward pass is possible after it, otherwise 0.
   *
   * @var int is_backward_possible.
   */
  int is_backward_possible;
};

/**
 * The calls. Only a refused forward pass of this dropout takes away the pass before.
 */
static const struct refused_call refused_calls[] = {
  {"a training without a dropout", 0.5, run_training, 0, 1, 1, 1},
  {"a training without an input", 0.5, run_training, 1, 0, 1, 0},
  {"a training without an output", 0.5, run_training, 1, 1, 0, 0},
  {"a training without a generator", 0.5, run_training_without_generator, 1, 1, 1, 0},
  {"a training with a rate of 0 and without an input", 0.0, run_training, 1, 0, 1, 0},
  {"a training with a rate of 0 and without an output", 0.0, run_training, 1, 1, 0, 0},
  {"an evaluation without a dropout", 0.5, dropout_forward_evaluation, 0, 1, 1, 1},
  {"an evaluation without an input", 0.5, dropout_forward_evaluation, 1, 0, 1, 0},
  {"an evaluation without an output", 0.5, dropout_forward_evaluation, 1, 1, 0, 0},
  {"a backward pass without a dropout", 0.5, run_backward, 0, 1, 1, 1},
  {"a backward pass without the gradient of the output", 0.5, run_backward, 1, 0, 1, 1},
  {"a backward pass without a place for the gradient", 0.5, run_backward, 1, 1, 0, 1},
};

/**
 * Check one call: it is refused, writes nothing, and leaves the right state behind.
 *
 * @param const struct refused_call *test
 *   The call.
 *
 * @return int
 *   How many checks failed.
 */
static int check_refused_call(const struct refused_call *test) {
  struct dropout *dropout = dropout_create(FEATURES, test->rate);
  double output[FEATURES];
  int first_status = run_training(dropout, values, output);
  double results[FEATURES];
  unit_test_mark_values(results, FEATURES, sizeof(double));
  struct dropout *given_dropout = (test->has_dropout != 0) ? dropout : NULL;
  const double *given_input = (test->has_input != 0) ? values : NULL;
  double *given_output = (test->has_output != 0) ? results : NULL;
  int status = test->run(given_dropout, given_input, given_output);
  int failure_count = unit_test_report(test->name, first_status == 0 && status == 1, "is refused");
  size_t change_count = unit_test_count_changes(results, FEATURES, sizeof(double));
  failure_count += unit_test_report(test->name, change_count == 0, "writes nothing");
  int backward_status = dropout_backward(dropout, values, output);
  failure_count += unit_test_report(test->name, backward_status == 1 - test->is_backward_possible, (test->is_backward_possible == 1) ? "leaves the pass before it" : "leaves no pass behind");
  status = run_training(dropout, values, output);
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
  (void)snprintf(name, sizeof(name), "draw %zu of %g", place + 1, number);  // The room is enough for each number.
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
