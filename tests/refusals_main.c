#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <allocator.h>
#include <allocator_counter.h>
#include "../include/dropout.h"

/**
 * Prints whether the library refused a call.
 *
 * The line goes to the standard error, where the messages of a library go too. On
 * the standard output it could be written over one of them, because each stream
 * has its own place in the file.
 *
 * @param const char *name
 *   What the call is.
 * @param int is_refused
 *   1 when it was refused, otherwise 0.
 */
static void print_refusal(const char *name, int is_refused) {
  fprintf(stderr, "%s: %s\n", name, (is_refused == 1) ? "refused" : "accepted");
}

/**
 * Prints whether the library refused to create a dropout, and frees one that it
 * created.
 *
 * @param const char *name
 *   What the call is.
 * @param struct dropout *dropout
 *   What the call gave.
 */
static void print_creation(const char *name, struct dropout *dropout) {
  print_refusal(name, dropout == NULL);
  dropout_destroy(dropout);
}

/**
 * Asks for a dropout with each argument that is refused, and then without memory.
 *
 * @param struct allocator_counter *counter
 *   The counter behind the allocator.
 */
static void refuse_creation(struct allocator_counter *counter) {
  struct dropout *dropout = dropout_create(0, 0.5);
  print_creation("dropout_create() for no features", dropout);
  dropout = dropout_create(2, 1.0);
  print_creation("dropout_create() with a rate of 1", dropout);
  dropout = dropout_create(2, -0.5);
  print_creation("dropout_create() with a negative rate", dropout);

  // The first allocation fails with all that follow, and then only the last one.
  allocator_counter_fail_from(counter, 1);
  dropout = dropout_create(2, 0.5);
  allocator_counter_fail_none(counter);
  print_creation("dropout_create() without any memory", dropout);
  allocator_counter_fail_once(counter, 2);
  dropout = dropout_create(2, 0.5);
  allocator_counter_fail_none(counter);
  print_creation("dropout_create() without memory for the last block", dropout);
}

/**
 * A generator that always draws the same number.
 *
 * @param void *state
 *   The number, a double.
 *
 * @return double
 *   The number.
 */
static double draw_constant(void *state) {
  const double *number = state;
  return *number;
}

/**
 * Calls every other function with each argument that is refused.
 *
 * @return int
 *   EXIT_SUCCESS, or EXIT_FAILURE when there is no dropout to call them with.
 */
static int refuse_calls(void) {
  struct dropout *dropout = dropout_create(2, 0.5);
  if (dropout == NULL) {
    return EXIT_FAILURE;
  }
  const double values[] = {1.0, 2.0};
  double results[] = {0.0, 0.0};
  double draw = 0.75;
  int status = dropout_forward(NULL, values, results, 1, draw_constant, &draw);
  print_refusal("dropout_forward() without a dropout", status);
  status = dropout_forward(dropout, NULL, results, 1, draw_constant, &draw);
  print_refusal("dropout_forward() without an input", status);
  status = dropout_forward(dropout, values, NULL, 1, draw_constant, &draw);
  print_refusal("dropout_forward() without an output", status);
  status = dropout_forward(dropout, values, results, 1, NULL, &draw);
  print_refusal("dropout_forward() without a generator", status);
  status = dropout_backward(NULL, values, results, 1);
  print_refusal("dropout_backward() without a dropout", status);
  status = dropout_backward(dropout, NULL, results, 1);
  print_refusal("dropout_backward() without a gradient", status);
  status = dropout_backward(dropout, values, NULL, 1);
  print_refusal("dropout_backward() without a place for the result", status);
  dropout_destroy(dropout);
  return EXIT_SUCCESS;
}

/**
 * Makes every call that the library must refuse, and prints whether it was
 * refused.
 *
 * The standard error goes where the standard output goes, and what comes there is
 * compared with tests/expected/refusals.txt. So a message of the library is seen,
 * wherever it was printed.
 *
 * @return int
 *   EXIT_SUCCESS, or EXIT_FAILURE when the test can't start.
 */
int main(void) {
  static struct allocator_counter counter;
  const FILE *errors = freopen("/dev/stdout", "a", stderr);
  if (errors == NULL || allocator_counter_start(&counter, NULL) != 0) {
    return EXIT_FAILURE;
  }
  const struct allocator counting_allocator = allocator_counter_functions(&counter);
  if (allocator_set(&counting_allocator) != 0) {
    return EXIT_FAILURE;
  }
  refuse_creation(&counter);
  return refuse_calls();
}
