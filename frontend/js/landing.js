/**
 * Landing page controller: initializes live quota status pill.
 */
document.addEventListener('DOMContentLoaded', () => {
  const pill = document.getElementById('landing-quota-pill');
  const text = document.getElementById('landing-quota-text');
  if (pill && text) {
    const hud = new QuotaHUD(pill, text);
    hud.refresh();
  }
});
