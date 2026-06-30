import React, { useState } from "react";
import { motion } from "framer-motion";
import {
  Bot,
  ExternalLink,
  Clock,
  CheckCircle,
  AlertCircle,
  Info,
} from "lucide-react";

interface Citation {
  id: string;
  score: number;
  meta: {
    title?: string;
    url?: string;
    path?: string;
    collection?: string;
    price?: number;
    category?: string;
    brand?: string;
    product_image?: string;
    image_url?: string;
    text?: string;
    // Rich metadata fields
    primary_material?: string;
    color?: string;
    pattern?: string;
    room_context?: string;
    brand_name?: string;
    price_band?: string;
    end_use?: string;
    country?: string;
    manufacturing_details?: string;
  };
}

interface QualityMetrics {
  grounding?: number;
  coverage?: number;
  action?: string;
}

interface TwoShotResponseData {
  response_type: string;
  message: string;
  blogs?: Citation[];
  products?: Citation[];
  timings?: {
    context_ms?: number;
    rewrite_ms?: number;
    retrieve_ms?: number;
    assemble_ms?: number;
    generate_ms?: number;
    process_turn_ms?: number;
    total_ms?: number;
    request_total_ms?: number;
  };
  quality_metrics?: QualityMetrics;
}

interface TwoShotResponseProps {
  data: TwoShotResponseData;
  timestamp: Date;
  onFollowUpClick?: (question: string) => void;
}

const TwoShotResponse: React.FC<TwoShotResponseProps> = ({
  data,
  timestamp,
  onFollowUpClick,
}) => {
  const [showDetails, setShowDetails] = useState(false);
  const [showCitations, setShowCitations] = useState(false);

  const formatTiming = (ms?: number) => {
    if (!ms) return "N/A";
    return `${ms.toFixed(0)}ms`;
  };

  const getQualityColor = (score?: number) => {
    if (!score) return "text-gray-500";
    if (score >= 0.8) return "text-green-500";
    if (score >= 0.6) return "text-yellow-500";
    return "text-red-500";
  };

  const getQualityIcon = (score?: number) => {
    if (!score) return <Info className="w-3 h-3" />;
    if (score >= 0.8) return <CheckCircle className="w-3 h-3" />;
    if (score >= 0.6) return <AlertCircle className="w-3 h-3" />;
    return <AlertCircle className="w-3 h-3" />;
  };

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -20 }}
      transition={{ duration: 0.4, ease: "easeOut" }}
      className="w-full"
    >
      <div className="flex items-start space-x-3 w-full">
        {/* Avatar */}
        <div className="w-8 h-8 rounded-full flex items-center justify-center flex-shrink-0 shadow-lg bg-gradient-to-r from-blue-400 to-blue-500">
          <Bot className="w-4 h-4 text-white" />
        </div>

        {/* Content */}
        <div className="flex-1 flex-stable">
          <div className="inline-block px-5 py-3 rounded-2xl shadow-lg max-w-xs lg:max-w-md backdrop-blur-sm border bg-white/80 dark:bg-gray-800/80 text-gray-800 dark:text-gray-100 border-white/50 dark:border-gray-600/50">
            <div className="text-sm leading-relaxed whitespace-pre-wrap font-medium">
              {data.message}
            </div>

            {/* Quality Metrics */}
            {data.quality_metrics && (
              <div className="mt-3 pt-3 border-t border-gray-200 dark:border-gray-600">
                <div className="flex items-center space-x-4 text-xs">
                  {data.quality_metrics.grounding !== undefined && (
                    <div
                      className={`flex items-center space-x-1 ${getQualityColor(
                        data.quality_metrics.grounding
                      )}`}
                    >
                      {getQualityIcon(data.quality_metrics.grounding)}
                      <span>
                        Grounding:{" "}
                        {(data.quality_metrics.grounding * 100).toFixed(0)}%
                      </span>
                    </div>
                  )}
                  {data.quality_metrics.coverage !== undefined && (
                    <div
                      className={`flex items-center space-x-1 ${getQualityColor(
                        data.quality_metrics.coverage
                      )}`}
                    >
                      {getQualityIcon(data.quality_metrics.coverage)}
                      <span>
                        Coverage:{" "}
                        {(data.quality_metrics.coverage * 100).toFixed(0)}%
                      </span>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* Sources (Blogs and Products) */}
            {((data.blogs && data.blogs.length > 0) ||
              (data.products && data.products.length > 0)) && (
              <div className="mt-3 pt-3 border-t border-gray-200 dark:border-gray-600">
                <button
                  onClick={() => setShowCitations(!showCitations)}
                  className="text-xs text-blue-600 dark:text-blue-400 hover:text-blue-800 dark:hover:text-blue-300 font-medium"
                >
                  {showCitations ? "Hide" : "Show"} Sources (
                  {(data.blogs?.length || 0) + (data.products?.length || 0)})
                </button>

                {showCitations && (
                  <div className="mt-2 space-y-2">
                    {/* Blog Sources */}
                    {data.blogs && data.blogs.length > 0 && (
                      <div className="space-y-2">
                        <div className="text-xs font-semibold text-gray-600 dark:text-gray-400">
                          Blog Sources:
                        </div>
                        {data.blogs.map((citation, index) => (
                          <div
                            key={`blog-${citation.id}`}
                            className="text-xs bg-blue-50 dark:bg-blue-900/20 p-2 rounded"
                          >
                            <div className="flex items-center justify-between">
                              <span className="font-medium">
                                [B{index + 1}]{" "}
                                {citation.meta?.title || "Blog Source"}
                              </span>
                              <span className="text-gray-500">
                                Score: {citation.score.toFixed(3)}
                              </span>
                            </div>
                            {citation.meta?.url && (
                              <a
                                href={citation.meta.url}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="text-blue-600 dark:text-blue-400 hover:underline flex items-center space-x-1 mt-1"
                              >
                                <ExternalLink className="w-3 h-3" />
                                <span>View Blog</span>
                              </a>
                            )}
                          </div>
                        ))}
                      </div>
                    )}

                    {/* Product Sources */}
                    {data.products && data.products.length > 0 && (
                      <div className="space-y-2">
                        <div className="text-xs font-semibold text-gray-600 dark:text-gray-400">
                          Product Sources:
                        </div>
                        {data.products.map((citation, index) => (
                          <div
                            key={`product-${citation.id}`}
                            className="text-xs bg-green-50 dark:bg-green-900/20 p-2 rounded"
                          >
                            <div className="flex items-center justify-between">
                              <span className="font-medium">
                                [P{index + 1}]{" "}
                                {citation.meta?.title || "Product"}
                              </span>
                              <span className="text-gray-500">
                                Score: {citation.score.toFixed(3)}
                              </span>
                            </div>
                            {/* Product Image */}
                            {citation.meta?.image_url && (
                              <div className="mb-2">
                                <img
                                  src={
                                    citation.meta.image_url.startsWith("http")
                                      ? citation.meta.image_url
                                      : `https://beautifulhomes.asianpaints.com${citation.meta.image_url}`
                                  }
                                  alt={citation.meta?.title || "Product"}
                                  className="w-full h-20 object-cover rounded"
                                  onError={(e) => {
                                    e.currentTarget.style.display = "none";
                                  }}
                                />
                              </div>
                            )}
                            {citation.meta?.price && (
                              <div className="text-green-600 dark:text-green-400 font-medium">
                                ₹{citation.meta.price.toLocaleString()}
                              </div>
                            )}
                            {citation.meta?.brand && (
                              <div className="text-gray-500">
                                Brand: {citation.meta.brand}
                              </div>
                            )}
                            {citation.meta?.category && (
                              <div className="text-gray-500">
                                Category: {citation.meta.category}
                              </div>
                            )}
                            {/* Rich Metadata Display */}
                            <div className="flex flex-wrap gap-1 mt-2">
                              {citation.meta?.primary_material && (
                                <span className="px-1.5 py-0.5 bg-blue-100 dark:bg-blue-900/30 text-blue-700 dark:text-blue-300 rounded text-xs">
                                  {citation.meta.primary_material}
                                </span>
                              )}
                              {citation.meta?.color && (
                                <span className="px-1.5 py-0.5 bg-purple-100 dark:bg-purple-900/30 text-purple-700 dark:text-purple-300 rounded text-xs">
                                  {citation.meta.color}
                                </span>
                              )}
                              {citation.meta?.pattern && (
                                <span className="px-1.5 py-0.5 bg-green-100 dark:bg-green-900/30 text-green-700 dark:text-green-300 rounded text-xs">
                                  {citation.meta.pattern}
                                </span>
                              )}
                              {citation.meta?.room_context && (
                                <span className="px-1.5 py-0.5 bg-orange-100 dark:bg-orange-900/30 text-orange-700 dark:text-orange-300 rounded text-xs">
                                  {citation.meta.room_context.replace("_", " ")}
                                </span>
                              )}
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {/* Performance Details */}
            {data.timings && (
              <div className="mt-3 pt-3 border-t border-gray-200 dark:border-gray-600">
                <button
                  onClick={() => setShowDetails(!showDetails)}
                  className="text-xs text-gray-600 dark:text-gray-400 hover:text-gray-800 dark:hover:text-gray-200 font-medium flex items-center space-x-1"
                >
                  <Clock className="w-3 h-3" />
                  <span>{showDetails ? "Hide" : "Show"} Performance</span>
                </button>

                {showDetails && (
                  <div className="mt-2 grid grid-cols-2 gap-2 text-xs">
                    <div>Context: {formatTiming(data.timings.context_ms)}</div>
                    <div>Rewrite: {formatTiming(data.timings.rewrite_ms)}</div>
                    <div>
                      Retrieve: {formatTiming(data.timings.retrieve_ms)}
                    </div>
                    <div>
                      Assemble: {formatTiming(data.timings.assemble_ms)}
                    </div>
                    <div>
                      Generate: {formatTiming(data.timings.generate_ms)}
                    </div>
                    <div>
                      Process: {formatTiming(data.timings.process_turn_ms)}
                    </div>
                    <div className="col-span-2 font-medium text-blue-600 dark:text-blue-400">
                      Internal Total: {formatTiming(data.timings.total_ms)}
                    </div>
                    <div className="col-span-2 font-bold text-green-600 dark:text-green-400 border-t pt-1">
                      Request Total:{" "}
                      {formatTiming(data.timings.request_total_ms)}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          <div className="text-xs text-gray-500 dark:text-gray-400 mt-1">
            {timestamp.toLocaleTimeString([], {
              hour: "2-digit",
              minute: "2-digit",
            })}
          </div>
        </div>
      </div>
    </motion.div>
  );
};

export default TwoShotResponse;
