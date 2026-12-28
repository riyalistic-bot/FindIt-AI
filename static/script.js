document.addEventListener("DOMContentLoaded", function () {

    // =====================================================
    // IMAGE PREVIEW
    // =====================================================

    function setupImageUpload(
        inputId,
        dropZoneId,
        previewId
    ) {

        const input =
            document.getElementById(inputId);

        const dropZone =
            document.getElementById(dropZoneId);

        const preview =
            document.getElementById(previewId);


        if (!input || !dropZone || !preview) {
            return;
        }


        function showPreview(file) {

            if (!file) {
                return;
            }


            if (!file.type.startsWith("image/")) {
                return;
            }


            const reader =
                new FileReader();


            reader.onload = function (event) {

                preview.src =
                    event.target.result;

                dropZone.classList.add(
                    "has-preview"
                );

            };


            reader.readAsDataURL(file);
        }


        input.addEventListener(
            "change",
            function () {

                if (this.files.length > 0) {

                    showPreview(
                        this.files[0]
                    );

                }

            }
        );


        // Drag & Drop

        dropZone.addEventListener(
            "dragover",
            function (event) {

                event.preventDefault();

                dropZone.classList.add(
                    "dragging"
                );

            }
        );


        dropZone.addEventListener(
            "dragleave",
            function () {

                dropZone.classList.remove(
                    "dragging"
                );

            }
        );


        dropZone.addEventListener(
            "drop",
            function (event) {

                event.preventDefault();

                dropZone.classList.remove(
                    "dragging"
                );


                const files =
                    event.dataTransfer.files;


                if (files.length > 0) {

                    input.files =
                        files;

                    showPreview(
                        files[0]
                    );

                }

            }
        );

    }


    // Search upload

    setupImageUpload(
        "searchImage",
        "searchDropZone",
        "searchPreview"
    );


    // Report upload

    setupImageUpload(
        "reportImage",
        "reportDropZone",
        "reportPreview"
    );


    // =====================================================
    // FORM LOADING STATE
    // =====================================================

    const forms =
        document.querySelectorAll(
            "form"
        );


    forms.forEach(function (form) {

        form.addEventListener(
            "submit",
            function () {

                const button =
                    form.querySelector(
                        ".full-button"
                    );


                if (!button) {
                    return;
                }


                button.classList.add(
                    "loading"
                );


                const original =
                    button.innerHTML;


                button.innerHTML =
                    "✦ &nbsp; AI is processing...";


                // Restore if browser stays on page

                setTimeout(
                    function () {

                        button.innerHTML =
                            original;

                        button.classList.remove(
                            "loading"
                        );

                    },
                    15000
                );

            }
        );

    });


    // =====================================================
    // SMOOTH NAVIGATION
    // =====================================================

    document.querySelectorAll(
        'a[href^="#"]'
    ).forEach(function (link) {

        link.addEventListener(
            "click",
            function (event) {

                const target =
                    document.querySelector(
                        this.getAttribute("href")
                    );


                if (target) {

                    event.preventDefault();

                    target.scrollIntoView({
                        behavior: "smooth"
                    });

                }

            }
        );

    });

});