#ifndef DROPOUT_H
#define DROPOUT_H

/**
 * Dropout structure definition.
 *
 * Dropout zeroes random elements of a vector during training and rescales
 * the rest, so the expected value of every element stays the same (the
 * inverted dropout of Srivastava et al., 2014):
 *
 * Formula: y_i = x_i * mask_i / (1 - rate)   (training)
 * Formula: y_i = x_i                         (eval, or rate = 0)
 *
 * where mask_i is 1 when the element is kept and 0 when it is dropped; an
 * element is kept when the caller's generator draws a value u >= rate, so
 * each element is kept with probability 1 - rate. At eval (is_training = 0)
 * or at rate = 0 the forward is the identity and draws nothing from the
 * generator.
 *
 * The mask of the latest forward is cached in the block, allocated at create
 * time, so a training step allocates nothing; the backward applies the same
 * scaling and must follow the forward with the same is_training.
 *
 * @see https://jmlr.org/papers/v15/srivastava14a.html Srivastava, Hinton,
 *   Krizhevsky, Sutskever and Salakhutdinov, "Dropout: A Simple Way to
 *   Prevent Neural Networks from Overfitting", 2014; Vaswani et al., "Attention
 *   Is All You Need", 2017, section 3.5.
 */
struct dropout {

  /**
   * The number of features the dropout spans.
   *
   * @var int features.
   */
  int features;

  /**
   * The dropout rate: the probability an element is dropped, in [0, 1).
   *
   * @var double rate.
   */
  double rate;

  /**
   * The kept-or-dropped mask of the latest forward, one value per feature.
   *
   * @var double *mask.
   */
  double *mask;
};

/**
 * Create a new dropout over the given number of features.
 *
 * The rate is the probability an element is dropped and must be in [0, 1):
 * a rate of 1 would divide by 1 - rate = 0. The mask buffer is allocated here,
 * so the forward and the backward allocate nothing.
 *
 * @param int features
 *   The number of features dropped independently.
 * @param double rate
 *   The probability an element is dropped, in [0, 1).
 *
 * @return struct dropout*
 *   The new dropout, which dropout_destroy() frees. NULL for fewer than one
 *   feature, for a rate outside [0, 1), or when the memory is missing.
 */
struct dropout *dropout_create(int features, double rate);

/**
 * Free the memory associated to a dropout.
 *
 * NULL-safe: destroying a NULL pointer does nothing.
 *
 * @param struct dropout *dropout
 *   The dropout to free; NULL is allowed.
 */
void dropout_destroy(struct dropout *dropout);

/**
 * Forward pass: drop elements during training, identity otherwise.
 *
 * Formula: y_i = x_i * mask_i / (1 - rate)   (training, rate > 0)
 * Formula: y_i = x_i                         (eval, or rate = 0)
 *
 * The mask is drawn from the caller's generator, one draw per feature in
 * order: element i is kept when the draw u satisfies u >= rate. At eval
 * (is_training = 0) or at rate = 0 the function writes the input into the
 * output and draws nothing, so the generator may be NULL then; whenever it
 * draws, the generator must not be NULL. The mask of this call is cached for
 * the backward.
 *
 * @param struct dropout *dropout
 *   The dropout.
 * @param const double *input
 *   The input vector, features values.
 * @param double *output
 *   The output buffer, features values; overwritten.
 * @param int is_training
 *   Non-zero during training, zero at eval.
 * @param double (*uniform)(void *state)
 *   The caller's generator: a value in [0, 1); must not be NULL when the
 *   call draws.
 * @param void *state
 *   The caller's generator state, passed back unchanged; NULL allowed.
 *
 * @return int
 *   0 on success. 1 when the dropout, the input or the output is NULL, or when
 *   the generator is NULL and the call has to draw. Nothing changes then.
 *
 * @see dropout_backward
 */
int dropout_forward(struct dropout *dropout, const double *input, double *output, int is_training, double (*uniform)(void *state), void *state);

/**
 * Backward pass: the gradients of the dropout.
 *
 * The dropout is linear in its input, so its gradient is the same scaling
 * the forward applied, through the mask of the latest forward:
 *
 * Formula: d_input_i = d_output_i * mask_i / (1 - rate)   (training, rate > 0)
 * Formula: d_input_i = d_output_i                         (eval, or rate = 0)
 *
 * It must follow the forward with the same is_training: the mask is the one
 * that forward drew.
 *
 * @param const struct dropout *dropout
 *   The dropout.
 * @param const double *d_output
 *   The gradient of the loss with respect to the output, features values.
 * @param double *d_input
 *   The gradient buffer for the input, features values; overwritten.
 * @param int is_training
 *   Non-zero during training, zero at eval; the same as the forward's.
 *
 * @return int
 *   0 on success, 1 when one of the three pointers is NULL. Nothing changes then.
 *
 * @see dropout_forward
 */
int dropout_backward(const struct dropout *dropout, const double *d_output, double *d_input, int is_training);

#endif // DROPOUT_H
