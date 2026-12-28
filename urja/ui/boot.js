// Classic (non-module) script loaded first so it can catch module load errors
// and forward them to the Python console via window.pywebview.api.log.
(function () {
  var queue = [];
  function send(msg) {
    var api = window.pywebview && window.pywebview.api;
    if (api && api.log) api.log(String(msg).slice(0, 500));
    else queue.push(msg);
  }
  window.addEventListener('pywebviewready', function () {
    while (queue.length) send(queue.shift());
  });
  window.addEventListener('error', function (e) {
    send('JS error: ' + e.message + ' @ ' + (e.filename || '') + ':' + (e.lineno || ''));
  });
  window.addEventListener('unhandledrejection', function (e) {
    send('JS rejection: ' + (e.reason && e.reason.message || e.reason));
  });
  window.urjaLog = send;
})();
