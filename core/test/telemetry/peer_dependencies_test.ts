/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import {readFileSync} from 'node:fs';
import {dirname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {describe, expect, it} from 'vitest';

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../..');

interface PackageManifest {
  dependencies?: Record<string, string>;
  devDependencies?: Record<string, string>;
  peerDependencies?: Record<string, string>;
  peerDependenciesMeta?: Record<string, {optional?: boolean}>;
}

function readManifest(packageDir: string): PackageManifest {
  return JSON.parse(
    readFileSync(join(REPO_ROOT, packageDir, 'package.json'), 'utf8'),
  );
}

describe('OpenTelemetry peerDependencies manifests', () => {
  it('declares @opentelemetry/api and @opentelemetry/api-logs as non-optional peerDependencies in core/package.json', () => {
    const corePkg = readManifest('core');

    for (const pkgName of ['@opentelemetry/api', '@opentelemetry/api-logs']) {
      expect(corePkg.peerDependencies).toHaveProperty(pkgName);
      expect(corePkg.devDependencies).toHaveProperty(pkgName);
      expect(corePkg.dependencies).not.toHaveProperty(pkgName);
      expect(corePkg.peerDependenciesMeta ?? {}).not.toHaveProperty(pkgName);
    }

    expect(corePkg.peerDependencies?.['@opentelemetry/api']).toBe('^1.9.0');
    expect(corePkg.peerDependencies?.['@opentelemetry/api-logs']).toBe(
      '>=0.200.0 <1.0.0',
    );
  });

  it('declares @opentelemetry/api as a non-optional peerDependency in integrations/package.json', () => {
    const integrationsPkg = readManifest('integrations');

    expect(integrationsPkg.peerDependencies).toHaveProperty(
      '@opentelemetry/api',
    );
    expect(integrationsPkg.devDependencies).toHaveProperty(
      '@opentelemetry/api',
    );
    expect(integrationsPkg.dependencies).not.toHaveProperty(
      '@opentelemetry/api',
    );
    expect(integrationsPkg.peerDependenciesMeta ?? {}).not.toHaveProperty(
      '@opentelemetry/api',
    );

    expect(integrationsPkg.peerDependencies?.['@opentelemetry/api']).toBe(
      '^1.9.0',
    );
  });
});
