// Arrow lives in the desktop main process. The renderer passes typed
// columns, so no Arrow library is loaded by the web Playground.
const {tableFromArrays, tableFromIPC, tableToIPC} = require('apache-arrow');

function writeDraws(columns) {
  const values = Object.values(columns);
  if (!values.length || !values[0].length || values.some(v =>
      !(v instanceof Float64Array || v instanceof Int32Array) || v.length !== values[0].length)) {
    throw new Error('Draw columns must have the same number of rows.');
  }
  return tableToIPC(tableFromArrays(columns), 'file');
}

function readDraws(bytes) {
  const table = tableFromIPC(bytes);
  const columns = Object.create(null);
  for (const [i, field] of table.schema.fields.entries()) {
    const vector = table.getChildAt(i);
    const data = vector.toArray();
    if (vector.nullCount || !(data instanceof Float64Array || data instanceof Int32Array)
        || data.length !== table.numRows || field.name in columns) throw new Error('Invalid run column.');
    columns[field.name] = data;
  }
  return columns;
}

module.exports = {writeDraws, readDraws};
