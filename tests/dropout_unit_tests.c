#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <test.h>
#include "../include/dropout.h"
#include "unit_test_generators.h"
#include "dropout_unit_tests.h"

/**
 * The tolerance of the checks on the hand-computed known answers, and the
 * looser tolerance of the finite-difference check, whose central differences
 * carry a truncation error.
 */
#define DROPOUT_TEST_TOLERANCE_KNOWN 1e-13
#define DROPOUT_TEST_TOLERANCE_FD 1e-6

/**
 * The central-difference step of the finite-difference gradient check.
 */
#define DROPOUT_TEST_FD_STEP 1e-6

/**
 * The largest output the finite-difference helper buffers; the checks stay
 * far below it.
 */
#define DROPOUT_TEST_MAX_OUTPUT 16

/**
 * Sums the dropout's outputs: the objective the finite-difference gradient
 * check differentiates, so its gradient with respect to the output is one
 * everywhere.
 *
 * @param struct dropout *dropout
 *   The dropout.
 * @param const double *input
 *   The input vector.
 *
 * @return double
 *   The sum of the dropout's outputs; NAN when the forward pass fails.
 */
static double dropout_sum_objective(struct dropout *dropout, const double *input) {
  // Run the forward pass into the fixed buffer. With the dropout off it
  // draws nothing, so the generator may be NULL. When the pass fails there is
  // no sum, and "not a number" fails every check that uses it.
  double output[DROPOUT_TEST_MAX_OUTPUT];
  if (dropout_forward(dropout, input, output, 1, NULL, NULL) != 0) {
    return NAN;
  }

  // Sum the outputs.
  double sum = 0.0;
  for (int i = 0; i < dropout->features; i++) {
    sum = sum + output[i];
  }
  return sum;
}

/**
 * Checks that a create call rejects invalid dimensions and rates.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_dropout_create_validation(void) {
  int failures = 0;

  // Invalid dimensions and rates give no dropout.
  const struct dropout *refused = dropout_create(0, 0.5);
  failures += unit_test_report("dropout_create()", refused == NULL, "it refuses 0 features");
  refused = dropout_create(-2, 0.5);
  failures += unit_test_report("dropout_create()", refused == NULL, "it refuses a negative number of features");
  refused = dropout_create(2, -0.1);
  failures += unit_test_report("dropout_create()", refused == NULL, "it refuses a negative rate");
  refused = dropout_create(2, 1.0);
  failures += unit_test_report("dropout_create()", refused == NULL, "it refuses a rate of 1");
  refused = dropout_create(2, 1.5);
  failures += unit_test_report("dropout_create()", refused == NULL, "it refuses a rate above 1");

  // A NaN rate fails both comparisons of the range check, and must be
  // rejected too.
  double nan_rate = nan("");
  refused = dropout_create(2, nan_rate);
  failures += unit_test_report("dropout_create()", refused == NULL, "it refuses a rate that is not a number");

  // Destroying NULL does nothing and must not crash.
  dropout_destroy(NULL);

  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks the training forward against hand-computed masks.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_dropout_forward_known_answer(void) {
  // A 4-feature dropout at rate 0.5; the stub returns this fixed sequence.
  // Hand-computed: an element is kept when its draw is at or above 0.5, and
  // the kept elements carry 1 / (1 - 0.5) = 2:
  //   draws (0.3, 0.7, 0.9, 0.1) -> mask (0, 1, 1, 0)
  //   input (1, 2, 3, 4)         -> output (0, 4, 6, 0)
  const double draws[] = {0.3, 0.7, 0.9, 0.1};
  struct unit_test_generator generator;
  unit_test_generator_init(&generator, draws, 4);

  struct dropout *dropout = dropout_create(4, 0.5);
  if (dropout == NULL) {
    fprintf(stderr, "Error: the test could not create the dropout.\n");
    return EXIT_FAILURE;
  }
  const double input[] = {1.0, 2.0, 3.0, 4.0};
  double output[4];
  if (dropout_forward(dropout, input, output, 1, unit_test_stub_uniform, &generator) != 0) {
    fprintf(stderr, "Error: the forward pass failed in the test.\n");
    dropout_destroy(dropout);
    return EXIT_FAILURE;
  }
  const double expected[] = {0.0, 4.0, 6.0, 0.0};

  int failures = 0;
  failures += unit_test_array("dropout: the training forward drops and rescales", output, expected, 4, DROPOUT_TEST_TOLERANCE_KNOWN);

  // The library drew exactly one value per feature, and only from the
  // caller's generator: four draws for four features.
  failures += unit_test_value("dropout: the forward drew one value per feature", (double)generator.draw_count, 4.0, 0.0);

  dropout_destroy(dropout);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks the identity at eval and at rate 0, with no draws.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_dropout_identity(void) {
  int failures = 0;

  // At eval, the training forward is the identity and draws nothing.
  const double draws[] = {0.1, 0.2, 0.3};
  struct unit_test_generator generator;
  unit_test_generator_init(&generator, draws, 3);
  struct dropout *dropout = dropout_create(3, 0.5);
  if (dropout == NULL) {
    fprintf(stderr, "Error: the test could not create the dropout.\n");
    return EXIT_FAILURE;
  }
  const double input[] = {1.0, -2.0, 3.0};
  double output[3];
  if (dropout_forward(dropout, input, output, 0, unit_test_stub_uniform, &generator) != 0) {
    fprintf(stderr, "Error: the forward pass failed in the test.\n");
    dropout_destroy(dropout);
    return EXIT_FAILURE;
  }
  failures += unit_test_array("dropout: the eval forward is the identity", output, input, 3, DROPOUT_TEST_TOLERANCE_KNOWN);
  failures += unit_test_value("dropout: the eval forward drew nothing", (double)generator.draw_count, 0.0, 0.0);

  // At rate 0, even the training forward is the identity and draws nothing.
  struct dropout *off = dropout_create(3, 0.0);
  if (off == NULL) {
    fprintf(stderr, "Error: the test could not create the dropout.\n");
    dropout_destroy(dropout);
    return EXIT_FAILURE;
  }
  struct unit_test_generator off_generator;
  unit_test_generator_init(&off_generator, draws, 3);
  if (dropout_forward(off, input, output, 1, unit_test_stub_uniform, &off_generator) != 0) {
    fprintf(stderr, "Error: the forward pass failed in the test.\n");
    dropout_destroy(off);
    dropout_destroy(dropout);
    return EXIT_FAILURE;
  }
  failures += unit_test_array("dropout: the rate-0 forward is the identity", output, input, 3, DROPOUT_TEST_TOLERANCE_KNOWN);
  failures += unit_test_value("dropout: the rate-0 forward drew nothing", (double)off_generator.draw_count, 0.0, 0.0);

  dropout_destroy(off);
  dropout_destroy(dropout);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks the backward pass: through the cached mask at training, the
 * identity at eval.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_dropout_backward_known_answer(void) {
  // The same hand-computed forward as the known-answer test: mask
  // (0, 1, 1, 0) at rate 0.5, so the training backward scales by 2 through
  // the mask: d_output (1, 1, 1, 1) -> d_input (0, 2, 2, 0). At eval the
  // gradient passes through unchanged.
  const double draws[] = {0.3, 0.7, 0.9, 0.1};
  struct unit_test_generator generator;
  unit_test_generator_init(&generator, draws, 4);

  struct dropout *dropout = dropout_create(4, 0.5);
  if (dropout == NULL) {
    fprintf(stderr, "Error: the test could not create the dropout.\n");
    return EXIT_FAILURE;
  }
  const double input[] = {1.0, 2.0, 3.0, 4.0};
  double output[4];
  if (dropout_forward(dropout, input, output, 1, unit_test_stub_uniform, &generator) != 0) {
    fprintf(stderr, "Error: the forward pass failed in the test.\n");
    dropout_destroy(dropout);
    return EXIT_FAILURE;
  }

  const double d_output[] = {1.0, 1.0, 1.0, 1.0};
  double d_input[4];
  int failures = 0;
  if (dropout_backward(dropout, d_output, d_input, 1) != 0) {
    fprintf(stderr, "Error: the backward pass failed in the test.\n");
    dropout_destroy(dropout);
    return EXIT_FAILURE;
  }
  const double expected_training[] = {0.0, 2.0, 2.0, 0.0};
  failures += unit_test_array("dropout: the training backward scales through the mask", d_input, expected_training, 4, DROPOUT_TEST_TOLERANCE_KNOWN);

  if (dropout_backward(dropout, d_output, d_input, 0) != 0) {
    fprintf(stderr, "Error: the backward pass failed in the test.\n");
    dropout_destroy(dropout);
    return EXIT_FAILURE;
  }
  failures += unit_test_array("dropout: the eval backward is the identity", d_input, d_output, 4, DROPOUT_TEST_TOLERANCE_KNOWN);

  dropout_destroy(dropout);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks both passes at a rate that differs from its rest, 1 - rate.
 *
 * At the rate 0.5 the two are the same number, so only another rate shows
 * which of them the scale uses.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_dropout_uneven_rate(void) {
  // Hand-computed at the rate 0.75, where the kept elements carry
  // 1 / (1 - 0.75) = 4. The first draw is the rate itself, which is kept, and
  // the second is the largest number below it, which is dropped:
  //   draws (0.75, below 0.75, 0.9, 0.1) -> mask (1, 0, 1, 0)
  //   input (1, 2, 3, 4)                 -> output (4, 0, 12, 0)
  //   d_output (5, 6, 7, 8)              -> d_input (20, 0, 28, 0)
  double just_below = nextafter(0.75, 0.0);
  const double draws[] = {0.75, just_below, 0.9, 0.1};
  struct unit_test_generator generator;
  unit_test_generator_init(&generator, draws, 4);

  struct dropout *dropout = dropout_create(4, 0.75);
  if (dropout == NULL) {
    fprintf(stderr, "Error: the test could not create the dropout.\n");
    return EXIT_FAILURE;
  }
  const double input[] = {1.0, 2.0, 3.0, 4.0};
  double output[4];
  if (dropout_forward(dropout, input, output, 1, unit_test_stub_uniform, &generator) != 0) {
    fprintf(stderr, "Error: the forward pass failed in the test.\n");
    dropout_destroy(dropout);
    return EXIT_FAILURE;
  }
  const double expected_output[] = {4.0, 0.0, 12.0, 0.0};
  int failures = 0;
  failures += unit_test_array("dropout: the forward at the rate 0.75", output, expected_output, 4, DROPOUT_TEST_TOLERANCE_KNOWN);

  const double d_output[] = {5.0, 6.0, 7.0, 8.0};
  double d_input[4];
  if (dropout_backward(dropout, d_output, d_input, 1) != 0) {
    fprintf(stderr, "Error: the backward pass failed in the test.\n");
    dropout_destroy(dropout);
    return EXIT_FAILURE;
  }
  const double expected_d_input[] = {20.0, 0.0, 28.0, 0.0};
  failures += unit_test_array("dropout: the backward at the rate 0.75", d_input, expected_d_input, 4, DROPOUT_TEST_TOLERANCE_KNOWN);

  dropout_destroy(dropout);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks the backward against finite differences with the dropout off.
 *
 * The mask is random, so the finite-difference check runs with the dropout
 * off, where the forward and the backward are the identity.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_dropout_finite_difference(void) {
  // The dropout off: rate 0, the forward is the identity and the objective
  // sums the inputs.
  struct dropout *dropout = dropout_create(3, 0.0);
  if (dropout == NULL) {
    fprintf(stderr, "Error: the test could not create the dropout.\n");
    return EXIT_FAILURE;
  }
  const double input[] = {0.5, -1.5, 2.0};
  const double d_output[] = {1.0, 1.0, 1.0};
  double d_input[3];
  if (dropout_backward(dropout, d_output, d_input, 1) != 0) {
    fprintf(stderr, "Error: the backward pass failed in the test.\n");
    dropout_destroy(dropout);
    return EXIT_FAILURE;
  }

  // Central differences of the objective over each input value.
  double numeric_d_input[3];
  for (int i = 0; i < 3; i++) {
    double perturbed_input[3];
    for (int k = 0; k < 3; k++) {
      perturbed_input[k] = input[k];
    }
    perturbed_input[i] = input[i] + DROPOUT_TEST_FD_STEP;
    double above = dropout_sum_objective(dropout, perturbed_input);
    perturbed_input[i] = input[i] - DROPOUT_TEST_FD_STEP;
    double below = dropout_sum_objective(dropout, perturbed_input);
    numeric_d_input[i] = (above - below) / (2.0 * DROPOUT_TEST_FD_STEP);
  }

  int failures = unit_test_array("dropout: d_input matches finite differences", d_input, numeric_d_input, 3, DROPOUT_TEST_TOLERANCE_FD);

  dropout_destroy(dropout);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks that the same generator sequence gives bit-identical outputs.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_dropout_determinism(void) {
  // Two generators holding the same sequence.
  const double sequence[] = {0.2, 0.4, 0.6, 0.8};
  struct unit_test_generator first_generator;
  struct unit_test_generator second_generator;
  unit_test_generator_init(&first_generator, sequence, 4);
  unit_test_generator_init(&second_generator, sequence, 4);

  struct dropout *first = dropout_create(4, 0.5);
  struct dropout *second = dropout_create(4, 0.5);
  if (first == NULL || second == NULL) {
    fprintf(stderr, "Error: the test could not create the dropouts.\n");
    dropout_destroy(first);
    dropout_destroy(second);
    return EXIT_FAILURE;
  }
  const double input[] = {1.0, 2.0, 3.0, 4.0};
  double first_output[4];
  double second_output[4];
  int first_result = dropout_forward(first, input, first_output, 1, unit_test_stub_uniform, &first_generator);
  int second_result = dropout_forward(second, input, second_output, 1, unit_test_stub_uniform, &second_generator);
  if (first_result != 0 || second_result != 0) {
    fprintf(stderr, "Error: the forward pass failed in the test.\n");
    dropout_destroy(first);
    dropout_destroy(second);
    return EXIT_FAILURE;
  }

  // The same sequence gives the same outputs, bit-identical, and the same
  // number of draws.
  int failures = unit_test_identical("dropout: the same generator sequence gives the same outputs", first_output, second_output, 4);
  failures += unit_test_report("dropout", first_generator.draw_count == second_generator.draw_count, "the same generator sequence gives the same draw count");

  dropout_destroy(first);
  dropout_destroy(second);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks that the forward refuses a missing dropout, input and output.
 *
 * @param struct dropout *dropout
 *   The dropout the calls use.
 *
 * @return int
 *   Returns 1 when each call returns the error 1, otherwise 0.
 */
static int dropout_forward_rejects_null_arguments(struct dropout *dropout) {
  const double input[] = {1.0, 1.0, 1.0};
  double output[3];
  int forward_null_dropout_rejects = dropout_forward(NULL, input, output, 1, NULL, NULL) == 1;
  int forward_null_input_rejects = dropout_forward(dropout, NULL, output, 1, NULL, NULL) == 1;
  int forward_null_output_rejects = dropout_forward(dropout, input, NULL, 1, NULL, NULL) == 1;
  if (forward_null_dropout_rejects && forward_null_input_rejects && forward_null_output_rejects) {
    return 1;
  }
  return 0;
}

/**
 * Checks that the backward refuses a missing dropout, d_output and d_input.
 *
 * @param struct dropout *dropout
 *   The dropout the calls use.
 *
 * @return int
 *   Returns 1 when each call returns the error 1, otherwise 0.
 */
static int dropout_backward_rejects_null_arguments(struct dropout *dropout) {
  const double d_output[] = {1.0, 1.0, 1.0};
  double d_input[3];
  int backward_null_dropout_rejects = dropout_backward(NULL, d_output, d_input, 1) == 1;
  int backward_null_d_output_rejects = dropout_backward(dropout, NULL, d_input, 1) == 1;
  int backward_null_d_input_rejects = dropout_backward(dropout, d_output, NULL, 1) == 1;
  if (backward_null_dropout_rejects && backward_null_d_output_rejects && backward_null_d_input_rejects) {
    return 1;
  }
  return 0;
}

/**
 * Checks that every function refuses the NULL argument it must not be NULL.
 *
 * @param struct dropout *dropout
 *   The dropout the calls use.
 *
 * @return int
 *   Returns 1 when every call returns the error 1, otherwise 0.
 */
static int dropout_functions_reject_null_arguments(struct dropout *dropout) {
  int forward_rejects = dropout_forward_rejects_null_arguments(dropout);
  int backward_rejects = dropout_backward_rejects_null_arguments(dropout);
  if (forward_rejects && backward_rejects) {
    return 1;
  }
  return 0;
}

/**
 * Checks the argument validation of the functions that take pointers.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_dropout_argument_validation(void) {
  int failures = 0;

  // A real dropout refuses a NULL argument where one is needed.
  struct dropout *dropout = dropout_create(3, 0.5);
  if (dropout == NULL) {
    fprintf(stderr, "Error: the test could not create the dropout.\n");
    return EXIT_FAILURE;
  }
  const double input[] = {1.0, 1.0, 1.0};
  double output[3];
  const int rejects_all = dropout_functions_reject_null_arguments(dropout);
  failures += unit_test_report("dropout", rejects_all, "the functions refuse each NULL argument");

  // The training forward at a nonzero rate needs the generator.
  const int status = dropout_forward(dropout, input, output, 1, NULL, NULL);
  failures += unit_test_report("dropout_forward()", status == 1, "training refuses no generator");

  dropout_destroy(dropout);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/** {@inheritdoc} */
int run_dropout_unit_tests(void) {
  // Show friendly message.
  printf("------------------- dropout -------------------\n");

  // Run every check; one failure does not stop the rest.
  int failures = 0;
  if (check_dropout_create_validation() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_dropout_forward_known_answer() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_dropout_identity() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_dropout_backward_known_answer() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_dropout_uneven_rate() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_dropout_finite_difference() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_dropout_determinism() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_dropout_argument_validation() == EXIT_FAILURE) {
    failures = failures + 1;
  }

  // The tests failed or succeeded.
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
