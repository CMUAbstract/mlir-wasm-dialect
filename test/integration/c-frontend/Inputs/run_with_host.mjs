// Runs a WASI command whose module imports env.scale and host.log-value, then
// calls its export exported-twice. import-export.c describes the module.

import { readFile } from 'node:fs/promises';
import { WASI } from 'node:wasi';

const wasi = new WASI({ version: 'preview1', returnOnExit: true });
const { instance } = await WebAssembly.instantiate(await readFile(process.argv[2]), {
  ...wasi.getImportObject(),
  env: { scale: (value) => value * 10 },
  host: { 'log-value': (value, number) => console.log(`log ${value} ${number}`) },
});
process.exitCode = wasi.start(instance);
console.log(`exported-twice(5) = ${instance.exports['exported-twice'](5)}`);
