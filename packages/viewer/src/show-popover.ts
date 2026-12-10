/** Keep plot settings accessible even in a short plot panel. */
export function showPopover(label: string, title: string) {
  const control = document.createElement('span');
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = 'Show ▾';
  button.title = title;
  const panel = document.createElement('div');
  panel.popover = 'auto';
  panel.setAttribute('role', 'group');
  panel.setAttribute('aria-label', label);
  Object.assign(panel.style, {
    position: 'fixed', inset: 'auto', margin: '0', padding: '0.5em 0.75em', borderRadius: '4px',
    color: 'var(--vscode-editor-foreground, CanvasText)', background: 'var(--vscode-editorWidget-background, Canvas)',
    border: '1px solid var(--vscode-panel-border, GrayText)',
  });
  button.popoverTargetElement = panel;
  control.append(button, panel);
  panel.addEventListener('toggle', () => {
    if (!panel.matches(':popover-open')) return;
    const r = button.getBoundingClientRect();
    panel.style.left = Math.max(4, Math.min(r.left, innerWidth - panel.offsetWidth - 4)) + 'px';
    panel.style.top = Math.max(4, Math.min(r.bottom + 4, innerHeight - panel.offsetHeight - 4)) + 'px';
  });
  return { control, button, panel };
}
