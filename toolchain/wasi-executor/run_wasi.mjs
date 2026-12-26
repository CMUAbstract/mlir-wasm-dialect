#!/usr/bin/env node

import { readFile } from 'node:fs/promises';
import { basename } from 'node:path';
import { parseArgs } from 'node:util';

const EXIT_TRAP = 134;
const EXIT_INVALID_MODULE = 125;
const EXIT_USAGE = 64;

function fail(kind, reason, exitCode) {
  const firstLine = String(reason).split('\n', 1)[0];
  process.stderr.write(`wasi-executor: ${kind}: ${firstLine}\n`);
  process.exit(exitCode);
}

// node:wasi announces itself as experimental on import; a guest's stderr must
// stay byte-for-byte its own, so that one warning is dropped at the source.
async function importWasiQuietly() {
  const emitWarning = process.emitWarning;
  process.emitWarning = (warning, ...rest) => {
    const type = typeof rest[0] === 'object' ? rest[0]?.type : rest[0];
    if (type !== 'ExperimentalWarning') emitWarning.call(process, warning, ...rest);
  };
  try {
    return await import('node:wasi');
  } finally {
    process.emitWarning = emitWarning;
  }
}

function parsePreopens(specs) {
  const preopens = {};
  for (const spec of specs) {
    const separator = spec.indexOf('=');
    if (separator <= 0) fail('usage', `--dir expects GUEST=HOST, got ${spec}`, EXIT_USAGE);
    preopens[spec.slice(0, separator)] = spec.slice(separator + 1);
  }
  return preopens;
}

function parseEnvironment(specs) {
  return Object.fromEntries(
    specs.map((spec) => {
      const separator = spec.indexOf('=');
      return separator < 0 ? [spec, ''] : [spec.slice(0, separator), spec.slice(separator + 1)];
    }),
  );
}

const { values: options, positionals } = parseArgs({
  options: {
    dir: { type: 'string', multiple: true, default: [] },
    env: { type: 'string', multiple: true, default: [] },
  },
  allowPositionals: true,
});

const [modulePath, ...guestArgs] = positionals;
if (!modulePath) {
  fail('usage', 'run_wasi.mjs [--dir GUEST=HOST]... [--env NAME=VALUE]... MODULE.wasm [ARGS...]', EXIT_USAGE);
}

const { WASI } = await importWasiQuietly();
const wasi = new WASI({
  version: 'preview1',
  args: [basename(modulePath), ...guestArgs],
  env: parseEnvironment(options.env),
  preopens: parsePreopens(options.dir),
  returnOnExit: true,
});

let instance;
try {
  const module = await WebAssembly.compile(await readFile(modulePath));
  instance = await WebAssembly.instantiate(module, wasi.getImportObject());
} catch (error) {
  fail('invalid-module', error.message ?? error, EXIT_INVALID_MODULE);
}

if (typeof instance.exports._start !== 'function') {
  fail('invalid-module', 'not a WASI command: no _start export', EXIT_INVALID_MODULE);
}

let exitCode;
try {
  exitCode = wasi.start(instance);
} catch (error) {
  const isStackExhaustion = error instanceof RangeError;
  if (!(error instanceof WebAssembly.RuntimeError) && !isStackExhaustion) throw error;
  fail('trap', isStackExhaustion ? 'call stack exhausted' : error.message, EXIT_TRAP);
}
process.exitCode = exitCode ?? 0;
