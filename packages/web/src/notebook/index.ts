// Only the web entry needs the notebook. Bundle it alongside the viewer to
// share the exact same sampler controls, execution path and table renderer.
import '../../../viewer/src/index.js';
import { mountScratch } from '../scratch.js';
import { mountNotebook } from './notebook.js';
import { isNotebook } from './files.js';

import { presentation } from '../../../viewer/src/math-presentation.js';

window.FlatPPLWebNotebook = { mount: mountNotebook, presentation, mountScratch, isNotebook };
