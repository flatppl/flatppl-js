// @flatppl/web — splash lines for the welcome screen.
//
// Lives on globalThis as window.FlatPPLWebSplash.

'use strict';

(function (globalScope: any) {
  // A tuple is a line with one link: text before, link label, URL, text after.
  type Splash = string | readonly [string, string, string, string];

  const SPLASHES: readonly Splash[] = [
    'Not straight, just flat.',
    'Our measures are non-binary.',
    'No normalisation required.',
    'Mixtures welcome.',
    'Every distribution has a right to its support.',
    'Be gay, do Bayes.',
    'Diversity is load-bearing in this codebase.',
    'Trans rights are a Dirac prior.',
    'superpose(love, love)',
    'Pride has full support on the reals.',
    '100% control-flow free!',
    'Now with no loops!',
    ['Also try ', 'Stan', 'https://mc-stan.org/docs/', '!'],
    ['Also try ', 'Wren.jl', 'https://juliabayes.org/Wren.jl/stable/', '!'],
    'draw responsibly.',
    "It's measures all the way down.",
    'Flatter than your prior.',
    'May contain traces of Radon–Nikodym.',
    'Normalise? You first.',
    'kernelof truth.',
    'Posterior not included.',
    'Trans rights are human rights.',
    'They/them is a valid binding.',
    'Pronouns are just named arguments.',
    'Love is love is a tautology.',
    'Gender is a distribution, not a point mass.',
    'Out and normalised.',
    'Bi means two modes.',
    'Ace of base measures.',
    "We're here, we're queer, we infer.",
    'Science is for everyone.',
    "Inclusion isn't an edge case.",
    'Equity is a fair prior.',
    'Diverse samples, better estimates.',
    "No one's an outlier here.",
    'You belong in the support.',
    'Protect trans kids.',
    'Diversity statement: yes.',
    'Still diverse. Still equitable. Still inclusive.',
    "Inclusion isn't up for review.",
    'DEI: not deprecated.',
    'Human rights: no breaking changes.',
    'Gay rights are a hard constraint.',
    'Trans rights are a hard constraint.',
    'Trans people belong in science.',
    'Gender-affirming care is health care.',
    'Misgendering is a type error.',
    'Blue, pink, white, pink, blue.',
    'Two categories were never enough.',
    "Rare isn't the same as wrong.",
    "Don't trim what you don't understand.",
    '#5BCEFA #F5A9B8 #FFFFFF',
    'Types are checked, never assumed.',
    'The mean describes no one.',
    'The tails are part of the distribution.',
    "If the model can't fit them, fix the model.",
    'Your prior is showing.',
    'Section 28: removed in 2003, reimplemented since.',
    'Section 28 2.0: nobody asked for this release.',
    'Section 28 was version one.',
    'Programming socks sold separately.',
    'Written in thigh-high socks.',
    'Blåhaj approves this model.',
    'Made by a girl, for everyone.',
    'Powered by C₁₈H₂₄O₂ and measure theory.',
    'Yes I know Rust, how did you guess?',
    'Girls who like girls who like Bayes.',
    'Fuelled by Monster and spite.',
    'Skirt go spinny, chain go mixy.',
    'Blåhaj is listed as a co-author.',
    'My other language is Rust.',
    'Easier than voice training.',
    'Girl dinner, girl maths, girl measure theory.',
    'Cargo cult? No, cargo build --release.',
    'Catgirl-driven development.',
    'Painted nails, clean diffs.',
    'Tested on a laptop with stickers.',
    'The stickers make the laptop faster.',
    'Miku inside!',
    'Get in the sampler, Shinji.',
    'Keyboard: clicky. Priors: sticky.',
    'Pastel theme not included. Yet.',
    'Plushie-assisted debugging.',
    'I am not a doll.',
    'Pattern blue. And pink. And white.',
    "It's fine to be here. It always was.",
    "A cruel angel's hypothesis.",
    'Misato says ship it.',
    'Third Impact was a breaking change.',
    'Sync ratio with the old name: 0%.',
    'Your model is valid and so are you.',
    "Frequentists welcome. We don't judge. Much.",
    "p < 0.05 isn't a personality.",
    'Now with 30% more tildes.',
    'Just breathe. You can do this.',
    'Bayesian by choice, not by birth.',
    'Flat priors are a lie. Flat languages are fine.',
    'Overfitting is just trying too hard to please.',
    'More data would be nice. So would a pony.',
    'A point estimate is a posterior with commitment issues.',
    'Measures first. Samples later.',
    'lawof and order.',
    'Some assembly required. Worth it.',
    'Priors: opinions with paperwork.',
    "A confidence interval isn't what you think it is.",
    'Finally running on the right hardware.',
    'Exchangeable, but never replaceable.',
    'Tilde, tilde, little star.',
    'Reify your dreams.',
    "You get to pick the name. That's the whole rule.",
    'The mirror is getting friendlier.',
    'It gets better. Then it gets good.',
    'Some people take the long way to themselves.',
    'Somebody had to write all of these.',
    'There are more of these than you think.',
    'Informed consent is a good model.',
    'Letters after your name. New name before them.',
    'I have two PhDs.',
    'First name: chosen. Last name: negotiable.',
    "Patience isn't the same as a waiting list.",
    'Peer reviewed by a plush shark.',
    'Hierarchies are only good in models.',
    'Dr. is gender neutral. Handy.',
    'New name on the paper. Same citations.',
    ':3',
    'nya ~ Normal(0, 1)',
    'meow.',
    'Pat pat. Good model.',
    "My PI said the logo can't have cat ears.",
    'Headpats per sample: 1.',
    'Blåhaj says hi.',
    'The shark sleeps on the keyboard.',
    'Tiny language. Big paws.',
    'Soft hoodie, hard maths.',
    'Runs on tea, snacks and a blanket.',
    'Certified silly.',
    'awoo ~ Poisson(3)',
    'Smol but well-typed.',
    'Striped socks give +2 to type inference.',
    'Pronouns in bio, tilde in model.',
    'Oversized hoodie energy.',
    'The group meeting ran over. Again.',
    'Poster session survivor.',
    'Free pizza at the seminar.',
    'The coffee machine is the real collaboration.',
    'First author, last to sleep.',
    'Closed on Sundays. The chains still run.',
    'Deutsche Bahn-level convergence guarantees.',
    'Pfand included.',
    'Brezn-driven development.',
    'The U6 was late, the model was not.',
    'Anmeldung not required.',
    'Mahlzeit!',
    'Printed, stamped and signed in triplicate.',
    'Nobody lives at the average.',
    'Rights are more important than your childhood.',
    'Check who the survey left out.',
    'Queer people have always done maths.',
    'Our support includes you.',
    "Happy pride. It's always pride.",
    'Be who you are, almost surely.',
    'Labels are optional. Records have them anyway.',
    'All measures are welcome. Even the unnormalised.',
    'Come as you are, leave as a posterior.',
    'Chosen family of distributions.',
    'Closet-free since version 0.0.',
    'Loop-free and proud.',
    'No if, no else, no problem.',
    'One binding at a time.',
    'Almost surely fun.',
    'pushfwd it real good.',
    'Prior experience not required.',
    'Likelihood of fun: high.',
    'Sampling is caring.',
    'Joint custody of the variables.',
    "Trust the process. It's stochastic.",
    'Reals only. And integers. And booleans.',
    'Free as in elementof.',
    'Lawful good: lawof(x).',
    'Conjugate and chill.',
    'Have you tried truncating it?',
    'iid: identical, independent, delightful.',
    'A monad is just a measure with opinions.',
    'Bayes would have used this.',
    'One model, many engines.',
    'Portable. Fits in a pocket.',
    'Works on my measure space.',
    'Statistically significant other.',
    'Now in colour!',
    'As seen on a whiteboard!',
    'Batteries not included.',
    'Made with measures!',
    "Try it, it's free!",
    'Open source!',
    'Runs in your browser!',
    'No install required!',
    'Certified organic priors.',
    'Fresh samples daily.',
    'Now 100% more flat.',
    'Declarative!',
    'Portable!',
    'Reproducible by design.',
    'Have you checked your priors?',
    'Check your units.',
    'Plot your data first.',
    "Correlation isn't causation.",
    'All models are wrong. Some are flat.',
    'Error bars sold separately.',
    'Handle with posterior care.',
    'R-hat approves.',
    'Four chains are better than one.',
    "Warm-up isn't optional.",
    'Keep calm and sample on.',
    'Thin responsibly.',
    'Seed 123, obviously.',
    'Probably.',
    'Roughly Normal.',
    'Heavy tails ahead.',
    'Mind the support.',
    'Log space is the best space.',
    'Take the log. Skip the underflow.',
    "Two sigma isn't a discovery.",
    "Five sigma or it didn't happen.",
    'Reads like maths.',
    'One name, one value.',
    "Statement order doesn't matter.",
    'Hello, measure!',
    'Draw first, ask questions later.',
    'Thanks for sampling with us.',
    'Powered by tildes.',
    'Your model here.',
    'Type less, infer more.',
    'Flat is the new deep.',
  ];

  let last = -1;

  /** Show a new random line. A click on the line shows another. */
  function show(el: HTMLElement): void {
    let index = Math.floor(Math.random() * SPLASHES.length);
    if (index === last) index = (index + 1) % SPLASHES.length;
    last = index;
    const splash = SPLASHES[index]!;
    if (typeof splash === 'string') {
      el.textContent = splash;
    } else {
      const link = document.createElement('a');
      link.textContent = splash[1];
      link.href = splash[2];
      link.target = '_blank';
      link.rel = 'noopener';
      el.replaceChildren(splash[0], link, splash[3]);
    }
    if (!el.dataset.bound) {
      el.dataset.bound = '1';
      el.addEventListener('click', function (event) {
        // A click on the link opens the page; a click beside it shows another line.
        if (!(event.target instanceof HTMLAnchorElement)) show(el);
      });
    }
  }

  /** Replace the text title with the logo drawing, chalk dust off. The text stays if the load fails. */
  async function mountLogo(el: HTMLElement): Promise<void> {
    if (el.dataset.logo) return;
    el.dataset.logo = '1';
    try {
      const response = await fetch('theme/assets/logo-master.svg');
      if (!response.ok) return;
      const svg = new DOMParser()
        .parseFromString(await response.text(), 'image/svg+xml').documentElement;
      if (svg.nodeName !== 'svg') return;
      svg.setAttribute('data-chalk', 'off');
      svg.setAttribute('aria-hidden', 'true');
      el.replaceChildren(svg);
    } catch { /* keep the text title */ }
  }

  globalScope.FlatPPLWebSplash = { show, mountLogo, SPLASHES };
})(globalThis);
