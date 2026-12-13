// Package the same production build that the web host deploys. Build tools
// have their own lockfile and never ship in the app.
import { build } from 'esbuild';
import { packager } from '@electron/packager';
import { execFileSync } from 'node:child_process';
import { cp, mkdir, mkdtemp, readFile, rm, symlink, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { tmpdir } from 'node:os';
import { createHash } from 'node:crypto';

const here = import.meta.dirname;
const root = resolve(here, '../..');
const platform = process.argv[2] || process.platform;
const arch = process.argv[3] || process.arch;
if (!['darwin arm64', 'linux x64', 'linux arm64'].includes(platform + ' ' + arch)) {
  throw Error('Choose darwin arm64, linux x64 or linux arm64.');
}
if (platform === 'darwin' && process.platform !== 'darwin') throw Error('Build the DMG on macOS.');
const pkg = JSON.parse(await readFile(join(here, 'package.json'), 'utf8'));
const out = join(here, 'dist');
const web = join(root, 'packages/web/dist');
const stage = await mkdtemp(join(tmpdir(), 'flatppl-package-'));
const dir = join(stage, 'app');
const run = (tool: string, ...args: string[]) => execFileSync(tool, args, {cwd:root, stdio:'inherit'});
try {
  run('npm', 'run', 'build', '--workspace=packages/web');
  await mkdir(dir);
  await mkdir(out, {recursive:true});
  for (const file of ['main.cjs', 'project.cjs', 'history.cjs', 'runs.cjs', 'preload.cjs', 'package.json'])
    await cp(join(here, file), join(dir, file));
  await build({entryPoints:[join(here,'arrow.cjs')], outfile:join(dir,'arrow.cjs'),
    bundle:true, platform:'node', format:'cjs', legalComments:'linked'});
  for (const name of ['LICENSE.txt','NOTICE.txt']) {
    await cp(join(here,'node_modules/apache-arrow',name), join(dir,'Arrow-'+name));
  }
  await cp(join(root, 'LICENSE'), join(dir, 'LICENSE'));
  await cp(web, join(dir, 'web'), {recursive:true});
  const image = join(web,'theme/assets/android-chrome-512x512.png');
  let icon = image;
  if (platform === 'darwin') {
    const set = join(stage,'FlatPPL.iconset');
    await mkdir(set);
    for (const size of [16,32,128,256,512]) {
      for (const scale of [1,2]) {
        const name = 'icon_' + size + 'x' + size + (scale === 2 ? '@2x' : '') + '.png';
        run('sips','-Z',String(size * scale),image,'--out',join(set,name));
      }
    }
    icon = join(stage, 'FlatPPL.icns');
    run('iconutil','-c','icns',set,'-o',icon);
  }
  const [target] = await packager({
    dir, out, platform, arch, icon, name:'FlatPPL', executableName:'FlatPPL',
    electronVersion:pkg.devDependencies.electron, appBundleId:'org.flatppl.desktop',
    appCategoryType:'public.app-category.education', asar:true, prune:false, overwrite:true,
    extendInfo:{
      CFBundleDocumentTypes:[{
        CFBundleTypeName:'FlatPPL model', CFBundleTypeRole:'Editor', LSHandlerRank:'Alternate',
        CFBundleTypeExtensions:['flatppl'], LSItemContentTypes:['org.flatppl.model'],
      }],
      UTExportedTypeDeclarations:[{
        UTTypeIdentifier:'org.flatppl.model', UTTypeDescription:'FlatPPL model',
        UTTypeConformsTo:['public.plain-text'], UTTypeTagSpecification:{'public.filename-extension':['flatppl']},
      }],
    },
    osxSign:platform === 'darwin' ? {identity:'-', identityValidation:false, preAutoEntitlements:false,
      preEmbedProvisioningProfile:false, optionsForFile:() => ({hardenedRuntime:false}), continueOnError:false} : undefined,
  });
  const stem = 'FlatPPL-' + pkg.version + '-' + (platform === 'darwin' ? 'mac' : platform) + '-' + arch;
  const artifact = join(out, stem + (platform === 'darwin' ? '.dmg' : '.tar.gz'));
  if (platform === 'darwin') {
    const app = join(target,'FlatPPL.app');
    run('codesign','--verify','--deep','--strict',app);
    const volume = join(stage,'volume');
    await mkdir(volume);
    run('ditto',app,join(volume,'FlatPPL.app'));
    await symlink('/Applications',join(volume,'Applications'));
    run('hdiutil','create','-ov','-volname','FlatPPL','-srcfolder',volume,'-fs','HFS+','-format','UDZO',artifact);
    run('hdiutil','verify',artifact);
  } else {
    await cp(image,join(target,'FlatPPL.png'));
    await cp(join(here,'install-desktop'),join(target,'install-desktop'));
    process.env.COPYFILE_DISABLE = '1';
    run('tar','--no-xattrs','-czf',artifact,'-C',out,'FlatPPL-linux-' + arch);
  }
  const hash = createHash('sha256').update(await readFile(artifact)).digest('hex');
  await writeFile(artifact + '.sha256', hash + '  ' + artifact.split('/').pop() + '\n');
  console.log(artifact, hash);
} finally {
  await rm(stage, {recursive:true, force:true});
}
