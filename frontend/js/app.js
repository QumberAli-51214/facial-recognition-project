/* FaceDesk front end (jQuery + canvas). */
$(function () {
  const screen = document.getElementById('screen'), ctx = screen.getContext('2d');
  const media = document.getElementById('media');
  let mode = 'image', session = 0, stream = null, socket = null, enrolStream = null;
  let shots = [], videoData = null, smooth = {}, liveFaces = [], mediaURL = null;

  /* ---------- helpers ---------- */
  function message(text, type = 'danger') {
    $('#message').attr('class', 'alert alert-' + type).text(text).toggleClass('d-none', !text);
  }
  function errorText(xhr) {
    if (xhr.status === 0) return 'Server not running. Start it (start.bat) and try again.';
    const detail = xhr.responseJSON && xhr.responseJSON.detail;
    return typeof detail === 'string' ? detail : 'Request failed (error ' + xhr.status + ').';
  }
  const busy = on => { $('#busy').toggleClass('d-none', !on); $('#image-run, #video-run').prop('disabled', on); };
  const upload = (url, data) => $.ajax({ url, method: 'POST', data, processData: false, contentType: false });

  function cameraError(error) {
    if (error.name === 'NotAllowedError') return 'Camera blocked. Allow camera access in the address bar and try again.';
    if (error.name === 'NotFoundError') return 'No camera was found on this computer.';
    if (error.name === 'NotReadableError') return 'The camera is in use by another application.';
    return 'Camera could not start: ' + error.message;
  }

  /* ---------- drawing ---------- */
  function size(width, height) {
    if (screen.width !== width || screen.height !== height) { screen.width = width; screen.height = height; }
    $('#screen').show(); $('#empty').hide();
  }
  function box(face, mirrored) {
    const b = face.box, x = mirrored ? screen.width - b.x - b.width : b.x;
    const colour = face.name === 'Unknown' ? '#ffab2e' : '#17b978';
    const font = Math.max(14, Math.round(screen.width / 42));
    const label = face.name + (face.name === 'Unknown' ? '' : '  ' + Math.round(face.confidence) + '%');
    ctx.lineWidth = Math.max(2, screen.width / 280);
    ctx.strokeStyle = colour; ctx.strokeRect(x, b.y, b.width, b.height);
    ctx.font = '600 ' + font + 'px Segoe UI, system-ui, sans-serif';
    const top = Math.max(0, b.y - font - 10);
    ctx.fillStyle = colour; ctx.fillRect(x, top, ctx.measureText(label).width + 14, font + 10);
    ctx.fillStyle = '#0d1426'; ctx.textBaseline = 'middle'; ctx.fillText(label, x + 7, top + (font + 10) / 2);
  }
  function listFaces(faces) {
    const $list = $('#faces').empty();
    if (!faces.length) { $list.append($('<li class="muted">').text('No face found.')); return; }
    faces.forEach(face => {
      const detail = face.distance == null ? 'Gallery is empty: enrol someone first'
        : 'distance ' + face.distance.toFixed(3) + ', match score ' + face.confidence + '%';
      $('<li>').toggleClass('unknown', face.name === 'Unknown')
        .append($('<b>').text(face.name), $('<small>').text(detail)).appendTo($list);
    });
  }

  /* ---------- switching modes ---------- */
  function stopAll() {
    session++;
    if (stream) stream.getTracks().forEach(t => t.stop());
    if (enrolStream) enrolStream.getTracks().forEach(t => t.stop());
    if (socket) socket.close();
    stream = socket = enrolStream = videoData = null; smooth = {}; liveFaces = [];
    media.pause(); media.srcObject = null; media.removeAttribute('src'); media.load();
    if (mediaURL) URL.revokeObjectURL(mediaURL);
    mediaURL = null;
    $('#enrol-video')[0].srcObject = null;
    $('#screen').hide(); $('#empty').show(); $('#playbar').addClass('d-none');
    $('#camera-start, #enrol-camera').prop('disabled', false); $('#camera-stop, #capture').prop('disabled', true);
    $('#latency, #fps').text('–'); $('#faces').html('<li class="muted">No results yet.</li>');
    busy(false); message('');
  }
  $('.mode').on('click', function () {
    stopAll();
    mode = $(this).data('mode');
    $('.mode').removeClass('active'); $(this).addClass('active');
    const working = ['image', 'video', 'webcam'].includes(mode);
    $('#workbench').toggleClass('d-none', !working);
    $('.toolbar').addClass('d-none').filter('[data-for="' + mode + '"]').removeClass('d-none');
    $('#enrol-view').toggleClass('d-none', mode !== 'enrol');
    $('#gallery-view').toggleClass('d-none', mode !== 'gallery');
    $('#empty').text({ image: 'Choose an image to begin.', video: 'Choose a video to begin.', webcam: 'Press Start camera.' }[mode] || '');
    if (mode === 'gallery') loadGallery();
  });

  /* ---------- image ---------- */
  $('#image-run').on('click', async function () {
    const file = $('#image-file')[0].files[0];
    if (!file) return message('Choose an image first.', 'warning');
    message(''); busy(true);
    const mine = session, form = new FormData();
    form.append('file', file);
    try {
      const data = await upload('/recognize', form);
      const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
      if (mine !== session) return;
      size(data.width, data.height);
      ctx.drawImage(bitmap, 0, 0, data.width, data.height);
      data.results.forEach(face => box(face, false));
      listFaces(data.results);
      $('#latency').text(data.latency_ms); $('#fps').text((1000 / data.latency_ms).toFixed(1));
      if (!data.faces_detected) message('No face found. Try a clearer, front-facing photo.', 'warning');
    } catch (error) {
      if (mine === session) message(error.status !== undefined ? errorText(error) : 'This image could not be shown.');
    } finally { if (mine === session) busy(false); }
  });

  /* ---------- video file ---------- */
  function facesAt(time) {                      // interpolate between processed frames
    const frames = videoData.frames;
    let low = 0, high = frames.length - 1;
    while (low < high) { const mid = (low + high + 1) >> 1; if (frames[mid].time <= time) low = mid; else high = mid - 1; }
    const now = frames[low], next = frames[low + 1];
    if (!next || next.time === now.time) return now.results;
    const part = Math.min(1, Math.max(0, (time - now.time) / (next.time - now.time)));
    return now.results.map(face => {
      const target = next.results.find(f => f.id === face.id);
      if (!target) return face;
      const mixed = {};
      for (const key in face.box) mixed[key] = face.box[key] + (target.box[key] - face.box[key]) * part;
      return Object.assign({}, face, { box: mixed });
    });
  }
  function renderVideo(mine) {
    if (mine !== session) return;
    if (media.readyState >= 2 && videoData) {
      size(videoData.width, videoData.height);
      ctx.drawImage(media, 0, 0, screen.width, screen.height);
      const faces = facesAt(media.currentTime);
      faces.forEach(face => box(face, false));
      listFaces(faces);
      $('#seek').val(media.currentTime / (media.duration || 1) * 1000);
      $('#clock').text(media.currentTime.toFixed(1) + ' s');
      $('#play').text(media.paused ? 'Play' : 'Pause');
    }
    requestAnimationFrame(() => renderVideo(mine));
  }
  $('#video-run').on('click', async function () {
    const file = $('#video-file')[0].files[0];
    if (!file) return message('Choose a video first.', 'warning');
    stopAll(); busy(true);
    const mine = session, form = new FormData();
    form.append('file', file);
    try {
      const data = await upload('/recognize-video', form);
      if (mine !== session) return;
      videoData = data;
      $('#latency').text(data.latency_ms); $('#fps').text(data.processing_fps);
      mediaURL = URL.createObjectURL(file);
      media.muted = true; media.src = mediaURL;
      media.onerror = () => message('The server read this video, but the browser cannot play it. Use an MP4 (H.264) or WebM file.');
      $('#playbar').removeClass('d-none');
      media.play().catch(() => {});
      renderVideo(mine);
      if (!data.frames.some(f => f.results.length)) message('No face found in this video.', 'warning');
    } catch (error) {
      if (mine === session) message(errorText(error));
    } finally { if (mine === session) busy(false); }
  });
  $('#play').on('click', () => (media.paused ? media.play() : media.pause()));
  $('#seek').on('input', function () { if (media.duration) media.currentTime = this.value / 1000 * media.duration; });

  /* ---------- live webcam ---------- */
  function renderCamera(mine) {
    if (mine !== session || !stream) return;
    if (media.videoWidth) {
      size(media.videoWidth, media.videoHeight);
      ctx.save(); ctx.translate(screen.width, 0); ctx.scale(-1, 1); ctx.drawImage(media, 0, 0); ctx.restore();
      liveFaces.forEach(face => {                // glide towards the newest box
        const shown = smooth[face.id] || Object.assign({}, face.box);
        for (const key in shown) shown[key] += (face.box[key] - shown[key]) * 0.35;
        smooth[face.id] = shown;
        box(Object.assign({}, face, { box: shown }), true);
      });
    }
    requestAnimationFrame(() => renderCamera(mine));
  }
  function connect(mine) {
    const grab = document.createElement('canvas');
    let received = 0, since = performance.now();
    socket = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws/live');
    const send = () => {
      if (mine !== session || socket.readyState !== WebSocket.OPEN) return;
      if (!media.videoWidth) return setTimeout(send, 50);
      grab.width = media.videoWidth; grab.height = media.videoHeight;
      grab.getContext('2d').drawImage(media, 0, 0);
      grab.toBlob(blob => { if (mine === session && socket.readyState === WebSocket.OPEN) socket.send(blob); }, 'image/jpeg', 0.8);
    };
    socket.onopen = send;
    socket.onmessage = event => {
      if (mine !== session) return;
      const data = JSON.parse(event.data);
      if (data.error) message(data.error);
      else {
        liveFaces = data.results;
        if (data.processed) { listFaces(liveFaces); $('#latency').text(data.latency_ms); }
        if (++received && performance.now() - since > 1000) {
          $('#fps').text((received * 1000 / (performance.now() - since)).toFixed(1));
          received = 0; since = performance.now();
        }
      }
      setTimeout(send, 30);
    };
    socket.onclose = () => { if (mine === session) { liveFaces = []; message('Server not running or connection lost. Restart the server, then press Start camera again.'); $('#camera-start').prop('disabled', false); } };
  }
  async function openCamera() {
    if (!navigator.mediaDevices) throw new Error('Open the app at http://127.0.0.1:8000 to use the camera.');
    return navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
  }
  $('#camera-start').on('click', async function () {
    stopAll(); $(this).prop('disabled', true);
    const mine = session;
    try {
      const acquired = await openCamera();
      if (mine !== session) return acquired.getTracks().forEach(t => t.stop());
      stream = acquired; media.muted = true; media.srcObject = stream; await media.play();
      $('#camera-stop').prop('disabled', false);
      renderCamera(mine); connect(mine);
    } catch (error) { stopAll(); message(cameraError(error)); }
  });
  $('#camera-stop').on('click', stopAll);

  /* ---------- enrolment ---------- */
  function showShots() {
    $('#shots').empty().append(shots.map(s => $('<img alt="Captured photo">').attr('src', s.url)));
  }
  $('#enrol-camera').on('click', async function () {
    const mine = session;
    try {
      const acquired = await openCamera();
      if (mine !== session) return acquired.getTracks().forEach(t => t.stop());
      enrolStream = acquired; $('#enrol-video')[0].srcObject = acquired;
      $(this).prop('disabled', true); $('#capture').prop('disabled', false);
    } catch (error) { message(cameraError(error)); }
  });
  $('#capture').on('click', function () {
    const video = $('#enrol-video')[0];
    if (!video.videoWidth) return;
    if (shots.length >= 10) return message('10 photos are enough. Enrol now.', 'info');
    const grab = document.createElement('canvas');
    grab.width = video.videoWidth; grab.height = video.videoHeight;
    grab.getContext('2d').drawImage(video, 0, 0);
    grab.toBlob(blob => { shots.push({ blob, url: URL.createObjectURL(blob) }); showShots(); }, 'image/jpeg', 0.92);
  });
  $('#clear-shots').on('click', () => { shots.forEach(s => URL.revokeObjectURL(s.url)); shots = []; showShots(); });
  $('#enrol-run').on('click', async function () {
    const name = $('#person').val().trim(), files = [...$('#person-files')[0].files];
    if (!name) return message('Type the person’s name.', 'warning');
    if (!files.length && !shots.length) return message('Choose photos or take some with the webcam.', 'warning');
    const form = new FormData();
    form.append('name', name);
    files.forEach(f => form.append('files', f));
    shots.forEach((s, i) => form.append('files', s.blob, 'webcam-' + (i + 1) + '.jpg'));
    $(this).prop('disabled', true); message('Enrolling…', 'info');
    try {
      const data = await upload('/enroll', form);
      message(data.name + ' enrolled: ' + data.added + ' photo(s) added, ' + data.samples + ' in total.' +
        (data.skipped.length ? ' Skipped: ' + data.skipped.join('; ') : ''), data.skipped.length ? 'warning' : 'success');
      $('#person-files').val(''); $('#clear-shots').trigger('click'); health();
    } catch (error) { message(errorText(error)); }
    finally { $(this).prop('disabled', false); }
  });

  /* ---------- gallery ---------- */
  async function loadGallery() {
    try {
      const data = await $.getJSON('/gallery'), $people = $('#people').empty();
      if (!data.people.length) return $people.append($('<p class="muted">').text('Nobody is enrolled yet. Open Enrol to add a person.'));
      data.people.forEach(person => {
        const remove = $('<button class="btn btn-sm btn-outline-danger tw-mt-1">Remove</button>').on('click', async () => {
          if (!confirm('Remove ' + person.name + ' from the gallery?')) return;
          try { await $.ajax({ url: '/gallery/' + encodeURIComponent(person.name), method: 'DELETE' }); loadGallery(); health(); }
          catch (error) { message(errorText(error)); }
        });
        const info = $('<div>').append($('<b>').text(person.name), $('<span class="muted small">').text(person.samples + ' photo(s)'), $('<br>'), remove);
        $('<div class="col-sm-6 col-lg-4">').append($('<div class="person">').append($('<img alt="">').attr('src', person.thumbnail), info)).appendTo($people);
      });
    } catch (error) { message(errorText(error)); }
  }

  /* ---------- settings and health ---------- */
  function saveSettings() {
    $.ajax({ url: '/settings', method: 'POST', contentType: 'application/json',
      data: JSON.stringify({ frame_stride: +$('#stride').val(), threshold: +$('#threshold').val() }) })
      .fail(xhr => message(errorText(xhr)));
  }
  $('#threshold').on('input', function () { $('#threshold-value').text((+this.value).toFixed(2)); }).on('change', saveSettings);
  $('#stride').on('change', saveSettings);
  function health() {
    $.getJSON('/health')
      .done(h => $('#health').attr('class', 'health ok').text('Model ready · ' + h.people + ' enrolled'))
      .fail(() => $('#health').attr('class', 'health down').text('Server not running'));
  }
  $.getJSON('/settings').done(s => {
    $('#stride').val(s.frame_stride); $('#threshold').val(s.threshold); $('#threshold-value').text(s.threshold.toFixed(2));
  });
  health(); setInterval(health, 5000);
  $(window).on('pagehide', stopAll);
});
