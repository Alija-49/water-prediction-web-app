// Basic JavaScript functionality for the water potability prediction app

document.addEventListener('DOMContentLoaded', function() {
    // File upload handling
    const fileInput = document.getElementById('file');
    const form = document.querySelector('form');
    
    if (fileInput && form) {
        form.addEventListener('submit', function(e) {
            if (!fileInput.value) {
                alert('Please select a CSV file to upload.');
                e.preventDefault();
                return false;
            }
            
            const fileName = fileInput.value.toLowerCase();
            if (!fileName.endsWith('.csv')) {
                alert('Please select a CSV file.');
                e.preventDefault();
                return false;
            }
        });
    }
    
    // Theme toggle functionality
    const themeToggle = document.getElementById('themeToggle');
    if (themeToggle) {
        themeToggle.addEventListener('click', function() {
            document.body.classList.toggle('dark-theme');
        });
    }
});

// Function to display loading spinner during file processing
function showLoading() {
    const submitButton = document.querySelector('button[type="submit"]');
    if (submitButton) {
        submitButton.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Processing...';
        submitButton.disabled = true;
    }
}

// Function to handle form submission with loading state
function handleFormSubmit(form) {
    showLoading();
    return true;
}