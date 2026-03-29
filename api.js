import axios from 'axios';

const api = axios.create({
  baseURL: 'http://localhost:5000/api',
  headers: {
    'Content-Type': 'multipart/form-data',
  },
});

export const uploadImage = async (file) => {
  const formData = new FormData();
  formData.append('image', file);
  const response = await api.post('/upload', formData);
  return response.data;
};

export const fetchHistory = async (limit = 10) => {
  const response = await axios.get(`http://localhost:5000/api/history?limit=${limit}`);
  return response.data;
};
