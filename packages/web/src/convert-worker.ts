// One conversion per worker. Closing it releases the importer's Wasm heap.
(() => {
  const worker = self as unknown as {
    onmessage: (event: MessageEvent<{ input: File | string; type: string }>) => void;
    postMessage: (message: unknown, transfer?: Transferable[]) => void;
  };
  worker.onmessage = async ({ data: { input, type } }) => {
    try {
      const source = typeof input === 'string' ? input : await input.text();
      // Inspect the envelope only. Pass the original bytes through to the
      // importer so numeric literals and duplicate keys survive validation.
      const model = JSON.parse(source);
      if (type !== 'hs3' && type !== 'pyhf') {
        if (model?.metadata?.hs3_version) type = 'hs3';
        else if (Array.isArray(model?.channels)) type = 'pyhf';
        else throw new Error('Choose an HS³ or pyhf model.');
      }
      const glue = './vendor/flatppl_wasm_api.js';
      const api = await import(glue);
      await api.default();
      if (type === 'hs3' && model?.metadata?.hs3_version === '0.3') {
        const archive = api.import_hs3(source);
        worker.postMessage({ archive }, [archive.buffer]);
      } else {
        worker.postMessage({ source: api.convert(source, type, 'flatppl') });
      }
    } catch (error) {
      worker.postMessage({ error: error instanceof Error ? error.message : String(error) });
    }
  };
})();
