import React, { useState, useEffect, useRef } from 'react';
import { UploadCloud, Image as ImageIcon, CheckCircle, Activity, History, Loader2, Leaf } from 'lucide-react';
import { uploadImage, fetchHistory } from '../api';
import { Doughnut } from 'react-chartjs-2';
import { Chart as ChartJS, ArcElement, Tooltip, Legend } from 'chart.js';

ChartJS.register(ArcElement, Tooltip, Legend);

export default function Dashboard() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const fileInputRef = useRef(null);

  useEffect(() => {
    loadHistory();
  }, []);

  const loadHistory = async () => {
    try {
      const data = await fetchHistory();
      if (data.success) {
        setHistory(data.history);
      }
    } catch (e) {
      console.error("Failed to load history", e);
    }
  };

  const handleFileSelect = (e) => {
    const selected = e.target.files[0];
    if (selected) {
      setFile(selected);
      setPreview(URL.createObjectURL(selected));
      setResult(null);
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
  };

  const handleDrop = (e) => {
    e.preventDefault();
    const dropped = e.dataTransfer.files[0];
    if (dropped) {
      setFile(dropped);
      setPreview(URL.createObjectURL(dropped));
      setResult(null);
    }
  };

  const handleAnalyze = async () => {
    if (!file) return;
    setLoading(true);
    try {
      const data = await uploadImage(file);
      if (data.success) {
        setResult(data);
        loadHistory();
      }
    } catch (error) {
      console.error("Analysis failed", error);
      alert("Analysis failed. Ensure backend is running.");
    } finally {
      setLoading(false);
    }
  };

  const chartData = {
    labels: [result?.prediction || 'Confidence', 'Uncertainty'],
    datasets: [
      {
        data: [result?.confidence || 0, 100 - (result?.confidence || 0)],
        backgroundColor: ['#22c55e', '#e2e8f0'],
        borderWidth: 0,
        hoverOffset: 4
      }
    ]
  };

  const chartOptions = {
    cutout: '75%',
    plugins: {
      legend: { display: false },
      tooltip: { enabled: false }
    }
  };

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10">
      {/* Header */}
      <header className="flex flex-col md:flex-row items-center justify-between mb-12 gap-6">
        <div className="flex items-center space-x-4">
          <div className="bg-brand-500 p-4 rounded-3xl shadow-[0_8px_30px_rgb(34,197,94,0.3)] transform transition-transform hover:scale-105">
            <Leaf className="w-8 h-8 text-white" />
          </div>
          <div>
            <h1 className="text-4xl font-extrabold text-gray-900 tracking-tight">Pollin <span className="text-brand-500">AI</span></h1>
            <p className="text-md text-gray-500 font-medium mt-1 tracking-wide uppercase">Botanical Analysis Engine</p>
          </div>
        </div>
        <div className="hidden md:flex items-center bg-white px-5 py-2.5 rounded-full shadow-sm border border-gray-100">
           <span className="w-2.5 h-2.5 bg-green-500 rounded-full animate-pulse mr-3"></span>
           <span className="text-sm font-semibold text-gray-700">Model: MobileNetV2 Active</span>
        </div>
      </header>

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-10">
        {/* Main Content */}
        <div className="xl:col-span-2 space-y-10">
          
          {/* Upload Card */}
          <div className="bg-white rounded-[2rem] p-8 md:p-10 shadow-sm border border-gray-100 relative overflow-hidden group transition-all duration-300 hover:shadow-xl hover:shadow-brand-500/5">
            <div className="absolute top-0 left-0 w-full h-1.5 bg-gradient-to-r from-brand-400 via-brand-500 to-brand-600 opacity-80"></div>
            
            <h2 className="text-2xl font-bold mb-8 flex items-center text-gray-800 tracking-tight">
              <UploadCloud className="w-6 h-6 mr-3 text-brand-500" />
              Upload Image
            </h2>

            <div 
              onClick={() => fileInputRef.current?.click()}
              onDragOver={handleDragOver}
              onDrop={handleDrop}
              className={`border-[3px] border-dashed rounded-[1.5rem] p-10 text-center cursor-pointer transition-all duration-300 relative overflow-hidden
                ${preview ? 'border-brand-500 bg-brand-50/50' : 'border-gray-200 hover:border-brand-400 hover:bg-gray-50'}`}
            >
              <input 
                type="file" 
                ref={fileInputRef} 
                onChange={handleFileSelect} 
                className="hidden" 
                accept="image/*"
              />
              
              {preview ? (
                <div className="relative w-full max-w-lg mx-auto aspect-video rounded-2xl overflow-hidden shadow-2xl bg-black/5 transform transition-transform hover:scale-[1.02]">
                  <img src={preview} alt="Preview" className="w-full h-full object-cover" />
                  <div className="absolute inset-0 bg-black/40 flex items-center justify-center opacity-0 hover:opacity-100 transition-opacity backdrop-blur-sm">
                    <p className="text-white font-semibold flex items-center bg-white/20 px-6 py-3 rounded-full"><ImageIcon className="w-5 h-5 mr-3"/> Change Image</p>
                  </div>
                </div>
              ) : (
                <div className="py-16 flex flex-col items-center">
                  <div className="bg-white p-6 rounded-3xl shadow-sm mb-6 inline-flex transform group-hover:-translate-y-2 transition-transform duration-300">
                    <ImageIcon className="w-12 h-12 text-brand-500" />
                  </div>
                  <p className="text-xl font-bold text-gray-700">Drag & drop your flora image</p>
                  <p className="text-md text-gray-400 mt-2 font-medium">or click to browse from your device</p>
                  <div className="mt-8 flex gap-3">
                    <span className="text-xs font-bold text-gray-400 bg-gray-100 px-4 py-1.5 rounded-full uppercase tracking-wider">JPG</span>
                    <span className="text-xs font-bold text-gray-400 bg-gray-100 px-4 py-1.5 rounded-full uppercase tracking-wider">PNG</span>
                    <span className="text-xs font-bold text-gray-400 bg-gray-100 px-4 py-1.5 rounded-full uppercase tracking-wider">WEBP</span>
                  </div>
                </div>
              )}
            </div>

            <div className="mt-10 flex justify-end">
              <button 
                onClick={handleAnalyze}
                disabled={!file || loading}
                className={`flex items-center px-10 py-4 rounded-2xl font-bold text-white transition-all shadow-xl text-lg 
                  ${!file ? 'bg-gray-200 text-gray-400 cursor-not-allowed shadow-none' : 
                    loading ? 'bg-brand-400' : 'bg-brand-600 hover:bg-brand-500 hover:shadow-brand-500/30 hover:-translate-y-1'}`}
              >
                {loading ? (
                  <><Loader2 className="w-6 h-6 mr-3 animate-spin" /> Deep Analyzing...</>
                ) : (
                  <><Activity className="w-6 h-6 mr-3" /> Execute Analysis</>
                )}
              </button>
            </div>
          </div>

          {/* Result Card */}
          {result && (
            <div className="bg-white rounded-[2rem] p-8 md:p-10 shadow-lg shadow-brand-500/5 border border-gray-100 animate-in fade-in slide-in-from-bottom-8 duration-700 relative overflow-hidden">
               <div className="absolute top-0 right-0 w-64 h-64 bg-brand-50 rounded-bl-full -z-10 opacity-50"></div>
              <h2 className="text-2xl font-bold mb-8 flex items-center text-gray-800 tracking-tight">
                <CheckCircle className="w-6 h-6 mr-3 text-brand-500" />
                Analysis Results
              </h2>
              
              <div className="flex flex-col md:flex-row items-center gap-12">
                <div className="w-56 h-56 relative group">
                  <div className="absolute inset-0 bg-brand-500 blur-[50px] opacity-20 group-hover:opacity-30 transition-opacity rounded-full"></div>
                  <Doughnut data={chartData} options={chartOptions} />
                  <div className="absolute inset-0 flex flex-col items-center justify-center">
                    <span className="text-5xl font-black text-gray-800 tracking-tighter">{result.confidence}%</span>
                    <span className="text-xs font-bold text-brand-600 uppercase tracking-widest mt-2">Match</span>
                  </div>
                </div>
                
                <div className="flex-1 text-center md:text-left">
                  <p className="text-sm font-bold text-gray-400 uppercase tracking-[0.2em] mb-3">Predicted Species / Class</p>
                  <h3 className="text-5xl font-black text-gray-900 mb-4 leading-tight">{result.prediction}</h3>
                  <div className="flex flex-wrap items-center justify-center md:justify-start gap-3 mb-6">
                    <div className="inline-flex items-center px-4 py-2 rounded-full bg-brand-50 text-brand-700 border border-brand-100 shadow-sm">
                      <Leaf className="w-4 h-4 mr-2" />
                      <span className="text-sm font-bold">{result.crop_type}</span>
                    </div>
                    {result.is_pollinated ? (
                      <div className="inline-flex items-center px-4 py-2 rounded-full bg-yellow-50 text-yellow-700 border border-yellow-100 shadow-sm">
                        <CheckCircle className="w-4 h-4 mr-2 text-yellow-500" />
                        <span className="text-sm font-bold">Pollinated</span>
                      </div>
                    ) : (
                      <div className="inline-flex items-center px-4 py-2 rounded-full bg-gray-50 text-gray-600 border border-gray-200 shadow-sm">
                        <Activity className="w-4 h-4 mr-2 text-gray-400" />
                        <span className="text-sm font-bold">Not Pollinated</span>
                      </div>
                    )}
                  </div>
                  <div className="inline-flex items-center px-5 py-2.5 rounded-full border border-gray-200 bg-white shadow-sm">
                    <Activity className="w-4 h-4 text-brand-500 mr-2" />
                    <span className="text-sm font-bold text-gray-700">Validated by MobileNetV2</span>
                  </div>
                </div>
              </div>
            </div>
          )}

        </div>

        {/* Sidebar History */}
        <div className="space-y-6">
          <div className="bg-white rounded-[2rem] p-8 shadow-sm border border-gray-100 h-full flex flex-col">
            <h2 className="text-xl font-bold mb-8 flex items-center text-gray-800 tracking-tight">
              <History className="w-6 h-6 mr-3 text-gray-400" />
              Recent Scans
            </h2>
            
            <div className="space-y-4 flex-1 overflow-y-auto pr-2 custom-scrollbar">
              {history.length === 0 ? (
                <div className="text-center py-20">
                  <div className="bg-gray-50 w-20 h-20 rounded-full flex items-center justify-center mx-auto mb-6">
                    <History className="w-8 h-8 text-gray-300" />
                  </div>
                  <p className="text-sm font-medium text-gray-500">Awaiting your first scan.</p>
                </div>
              ) : (
                history.map((item, idx) => (
                  <div key={idx} className="group p-5 rounded-3xl hover:bg-white hover:shadow-lg hover:shadow-gray-200/50 border border-transparent hover:border-gray-100 transition-all duration-300 flex items-center cursor-default bg-gray-50/50">
                    <div className="w-14 h-14 rounded-2xl bg-white shadow-sm flex flex-col items-center justify-center flex-shrink-0 mr-5 text-brand-600 border border-gray-100">
                      <span className="text-sm font-black">{Math.round(item.confidence)}%</span>
                    </div>
                    <div className="flex-1 min-w-0">
                      <div className="flex justify-between items-center mb-1">
                        <p className="text-md font-bold text-gray-900 truncate pr-2">{item.predicted_class}</p>
                        {item.is_pollinated && <CheckCircle className="w-4 h-4 text-yellow-500 flex-shrink-0" title="Pollinated"/>}
                      </div>
                      <div className="flex justify-between items-center">
                        <p className="text-xs font-semibold text-brand-600 truncate uppercase tracking-wider">{item.crop_type}</p>
                        <p className="text-xs font-semibold text-gray-400 truncate uppercase tracking-wider">{new Date(item.timestamp).toLocaleDateString()}</p>
                      </div>
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
