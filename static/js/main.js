document.addEventListener('DOMContentLoaded', function () {
    const uploadInput = document.getElementById('video');
    uploadInput.addEventListener('change', function () {
      const fileName = this.files[0]?.name;
      if (fileName) {
        alert(`You selected: ${fileName}`);
      }
    });
  });
  