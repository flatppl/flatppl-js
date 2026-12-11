'use strict';

/** Workers run straight through. A UI can yield between compiler passes. */
function runPreparation<T>(steps: Generator<void, T>, pause?: () => Promise<void>): T | Promise<T> {
  const deadline = pause ? performance.now() + 16 : Infinity;
  for (;;) {
    const step = steps.next();
    if (step.done) return step.value;
    if (pause && performance.now() >= deadline) {
      return pause().then(() => runPreparation(steps, pause));
    }
  }
}

module.exports = { runPreparation };
