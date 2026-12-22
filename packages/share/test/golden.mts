// Tokens that the playground and the extension both open and make.
// Keep the original v1 tokens fixed. Never reuse a retired version number.
import type { ShareMember, ShareView } from '../src/format.ts';

const encode = (text: string) => new TextEncoder().encode(text);
const prior = encode('mu ~ Normal(0.0, 10.0)\n');

export const GOLDEN: { name: string; view: ShareView; members: ShareMember[]; link: string; qr: string }[] = [
  {
    name: 'single file',
    view: { model: '', target: '' },
    members: [{ name: 'main.flatppl', kind: 'file', bytes: encode('mu ~ Normal(0.0, 1.0)\n') }],
    link: 'ASAZZQAAKAAAFm11AQAvMs20',
    qr: '~98035076795119991792671533080778818899380',
  },
  {
    name: 'members with a directory and a link',
    view: { model: '', target: '' },
    members: [
      { name: 'main.flatppl', kind: 'file', bytes: encode('m = load_module("modules/prior.flatppl")\nx ~ Normal(m.mu, 1.0)\n') },
      { name: 'data', kind: 'directory', bytes: new Uint8Array() },
      { name: 'modules/prior.flatppl', kind: 'file', bytes: prior },
      { name: 'prior.flatppl', kind: 'symlink', bytes: encode('modules/prior.flatppl') },
    ],
    link: 'ASCdrQEAiAAAP3gubXUBBAAAFRcKAg0VDPwA6VAtZahuWx_wdYQi9IXxiaHAP8-bcodQ90_2OGM4lqI',
    qr: '~53702970339676262100563665257105057898337673562604515542193827743905569873152674775648934627703903240262374503351841823457693877582329058978',
  },
  {
    name: 'view with model and target',
    view: { model: 'modules/prior.flatppl', target: 'mu' },
    members: [
      { name: 'main.flatppl', kind: 'file', bytes: encode('m = load_module("modules/prior.flatppl")\n') },
      { name: 'modules/prior.flatppl', kind: 'file', bytes: prior },
    ],
    link: 'ASByJQEAQBUCbXUpABcKCfxfqHlOS_goUzjubk4movEaWbVNIfY3uTUz',
    qr: '~616116654124892862778121128305370117426646666735270036037955151123458768903948301651304777638294835',
  },
  {
    name: 'edited source, data and a target',
    view: { model: '', target: 'counts_data' },
    members: [
      { name: 'main.flatppl', kind: 'file', bytes: encode('flatppl_compat = "0.1"\n\n'
        + '# Five counts observed with the same exposure and one shared Poisson rate.\n'
        + 'counts_data = load_data("data.json", cartpow(reals, 5))\n') },
      { name: 'data.json', kind: 'file', bytes: encode('[2,3,7,6,4]') },
    ],
    link: 'ASDBJQIAiAALmwFuLjUACQtbNyw2LDRdEvxHMMQIWIaaI3JdbchlhXxqMdtE8-op5DA9ZHEAFnLSMbj3z8PidoM5A-P5eMhNcgI',
    qr: '~71417759225864081019142167545302388150839908561771386870279850670115218012943086380452181225965587315648157204592361037121905052339108683210624796641224159010372532965722649090',
  },
  {
    name: 'version 6 with packed decimal digits',
    view: { model: '', target: '' },
    members: [{ name: 'main.flatppl', kind: 'file', bytes: encode('flatppl_compat = "0.1"\n'
      + 'x ~ Normal(0.0, 1.0)\ny = [0.100158442710561, 0.1344521900143]\n') }],
    link: 'BiBPTQEAyAAAVXgx_wcsIAZdCisBWhUtIj0FRypUDwAE_CLLJXkrkg_ZUuUIKwqSG8YD',
    qr: '~15819405113759568234906854718039622924535644980604035408766270386363602161636270679429610140298501052966828420157847356931',
  },
];

/** Members as the archive reader lists them, in name order, comparable with deepEqual. */
export function comparable(members: ShareMember[]) {
  return members.map(m => [m.name, m.kind, Array.from(m.bytes)]).sort((a, b) => a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0);
}
