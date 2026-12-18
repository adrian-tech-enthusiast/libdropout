#ifndef DROPOUT_UNIT_TESTS_H
#define DROPOUT_UNIT_TESTS_H

/**
 * Runs the unit tests of the dropout.
 *
 * The tests cover the create validation, the forward pass with a stub
 * generator and hand-computed masks, the identity at eval and at rate 0, the
 * backward pass through the cached mask, a finite-difference gradient check
 * with the dropout off, the determinism of the same generator sequence, and
 * the validation of the arguments.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
int run_dropout_unit_tests(void);

#endif // DROPOUT_UNIT_TESTS_H
