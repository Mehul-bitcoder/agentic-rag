import React, { useState, useRef, useEffect, useCallback } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {} from "lucide-react";
import { v4 as uuidv4 } from "uuid";
import ChatMessage from "./components/ChatMessage";
import AnimatedTextarea from "./components/AnimatedTextarea";
import TypingIndicator from "./components/TypingIndicator";
import DarkModeToggle from "./components/DarkModeToggle";
import { useDarkMode } from "./hooks/useDarkMode";
import logoImage from "./assets/images/logos/BH-AP-logo.png";
import logoImageMain from "./assets/images/logos/bh-logo-main.png";
import logoImageAP from "./assets/images/logos/asian-paint-ap-logo.png";

interface Product {
  name: string;
  price: string;
  url: string;
  featuredImg?: string;
  discounted_price?: string;
  discount_percentage?: string;
  // Add metadata field for backend data
  metadata?: {
    image_url?: string; // Primary image field from backend
    product_image?: string; // Alternative image field
    [key: string]: any;
  };
}

interface ProductResponseData {
  type: string;
  summary: string;
  products: Product[];
}

interface CategoryNotFoundData {
  type: string;
  requested_category: string;
  available_categories: string[];
  message: string;
}

interface BudgetConstraintData {
  type: string;
  category: string;
  requested_budget: string;
  message: string;
}

interface CategoryListData {
  type: string;
  categories: string[];
  message: string;
}

interface ProductDetailData {
  type: string;
  product_name: string;
  details: Record<string, string>;
  message: string;
}

interface TextResponseData {
  type: string;
  message: string;
}

interface Message {
  id: string;
  content:
    | string
    | ProductResponseData
    | ProductDetailData
    | CategoryNotFoundData
    | BudgetConstraintData
    | CategoryListData
    | TextResponseData
    | string[];
  sender: "user" | "ai";
  timestamp: Date;
  userQuery?: string;
}

function App() {
  const { isDark, toggleTheme, mounted } = useDarkMode();

  // Generate a unique session ID for this conversation
  const [sessionId] = useState(() => {
    // Check if we have a stored session ID
    const stored = localStorage.getItem("chat_session_id");
    if (stored) return stored;

    // Generate new session ID using uuid for better uniqueness
    const newSessionId = `session_${uuidv4()}`;
    localStorage.setItem("chat_session_id", newSessionId);
    return newSessionId;
  });

  const [messages, setMessages] = useState<Message[]>([
    {
      id: "1",
      content:
        "Hello! I'm your home decor assistant. How can I help you today?",
      sender: "ai",
      timestamp: new Date(),
    },
  ]);
  const [inputValue, setInputValue] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [isInputFocused, setIsInputFocused] = useState(false);

  // New state for product selection management
  const [selectedProducts, setSelectedProducts] = useState<any[]>([]);

  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  // Handle product selection from any component
  const handleProductSelection = useCallback(
    (product: any, selected: boolean) => {
      setSelectedProducts((prev) => {
        if (selected) {
          // Add product if not already selected
          if (!prev.some((p) => p.product_id === product.product_id)) {
            return [...prev, product];
          }
        } else {
          // Remove product if selected
          return prev.filter((p) => p.product_id !== product.product_id);
        }
        return prev;
      });
    },
    []
  );

  // Handle switching between different product views
  const handleProductViewChange = useCallback(
    (view: "search" | "selection" | "details") => {
      // Handle product view change if needed
    },
    []
  );

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const handleSendMessage = async () => {
    if (!inputValue.trim() || isLoading) return;

    const userMessage: Message = {
      id: Date.now().toString(),
      content: inputValue.trim(),
      sender: "user",
      timestamp: new Date(),
    };

    setMessages((prev) => [...prev, userMessage]);
    setInputValue("");
    setIsLoading(true);

    try {
      const requestStartTime = performance.now();
      console.log(`[SESSION] Using session ID: ${sessionId}`);

      // Build conversation history for the /ask endpoint
      const conversationHistory = messages
        .filter((msg) => msg.sender === "user" || msg.sender === "ai")
        .slice(-10) // Keep last 10 messages to avoid token limits
        .map((msg) => ({
          role: msg.sender === "user" ? "user" : "assistant",
          content:
            typeof msg.content === "string"
              ? msg.content
              : typeof msg.content === "object" &&
                msg.content &&
                "message" in msg.content
              ? (msg.content as any).message
              : JSON.stringify(msg.content),
        }));

      const endpoint = "http://127.0.0.1:8000/ask";
      console.log(`[MODE] Using 2-shot backend approach with /ask endpoint`);

      const fetchStartTime = performance.now();
      const response = await fetch(endpoint, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          query: userMessage.content,
          conversation_history: conversationHistory,
          session_id: sessionId,
        }),
      });

      if (!response.ok) {
        throw new Error(
          `Failed to get response: ${response.status} ${response.statusText}`
        );
      }

      const fetchEndTime = performance.now();

      // Optimize JSON parsing for large responses
      const responseText = await response.text();
      const parseStartTime = performance.now();
      const data = JSON.parse(responseText);
      const parseEndTime = performance.now();

      // Log frontend timing
      const networkTime = fetchEndTime - fetchStartTime;
      const parseTime = parseEndTime - parseStartTime;
      const totalFrontendTime = parseEndTime - requestStartTime;

      console.log(
        `[TIMING] Network: ${networkTime.toFixed(
          2
        )}ms, Parse: ${parseTime.toFixed(
          2
        )}ms, Total Frontend: ${totalFrontendTime.toFixed(2)}ms`
      );
      console.log("Response text size:", responseText.length, "characters");
      console.log(
        "Parsed data size:",
        JSON.stringify(data).length,
        "characters"
      );

      // Log response structure for debugging
      console.log("Response structure:", {
        answer_length: data.answer?.length || 0,
        blogs_count: data.blogs?.length || 0,
        products_count: data.products?.length || 0,
        timings_keys: Object.keys(data.timings || {}),
      });

      // Optimized response processing
      const processingStartTime = performance.now();
      let parsedContent: any;

      // The /ask endpoint returns: { answer, blogs, products, session_id, timings, quality_metrics }
      if (data.answer) {
        const productCitations = data.products || [];
        const blogCitations = data.blogs || [];

        if (productCitations.length > 0) {
          // Streamlined product processing
          parsedContent = {
            response_type: "product_suggestion",
            message: data.answer,
            products: productCitations.map((citation: any) => ({
              name: citation.meta?.title || "Product",
              price: citation.meta?.price?.toString() || "0",
              url: "#",
              featuredImg: citation.meta?.image_url
                ? citation.meta.image_url.startsWith("http")
                  ? citation.meta.image_url
                  : `https://beautifulhomes.asianpaints.com${citation.meta.image_url}`
                : citation.meta?.product_image || null,
              description:
                citation.meta?.description || "Beautiful home decor product",
              product_id: citation.id || `product_${Date.now()}`,
              category: citation.meta?.category || "",
              brand: citation.meta?.brand || "",
              metadata: citation.meta || {}, // Preserve the full metadata object
            })),
            blogs: blogCitations,
            timings: data.timings,
          };
        } else if (blogCitations.length > 0) {
          // Streamlined blog processing
          parsedContent = {
            response_type: "knowledge_blog",
            message: data.answer,
            blogs: blogCitations.map((citation: any) => ({
              title: citation.meta?.title || "Design Tips",
              url: citation.meta?.url || "#",
              source: "Beautiful Homes",
            })),
            products: productCitations,
            timings: data.timings,
          };
        } else {
          // Simplified greeting detection
          const answerText = data.answer.toLowerCase();
          const isGreeting =
            /hello|hi|welcome|greetings|happy to help|which room|preferred style/.test(
              answerText
            );

          parsedContent = isGreeting
            ? {
                response_type: "greeting",
                message: data.answer,
                suggested_actions: [],
                follow_up_questions: [
                  "What room are you focusing on?",
                  "Do you have a particular style in mind?",
                  "What is your budget for this project?",
                ],
              }
            : data.answer;
        }
      } else {
        parsedContent =
          data.message ||
          "I received your message but couldn't process it properly.";
      }

      const processingEndTime = performance.now();
      const processingTime = processingEndTime - processingStartTime;

      console.log(`[TIMING] Processing: ${processingTime.toFixed(2)}ms`);
      console.log(
        `[TIMING] Final parsed content size: ${
          JSON.stringify(parsedContent).length
        } characters`
      );

      const aiMessage: Message = {
        id: `ai_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`, // Unique ID to prevent conflicts
        content: parsedContent,
        sender: "ai",
        timestamp: new Date(),
        userQuery:
          typeof userMessage.content === "string"
            ? userMessage.content
            : undefined,
      };

      // Use callback to prevent unnecessary re-renders
      const renderStartTime = performance.now();
      setMessages((prev) => {
        // Check if message already exists to prevent duplicates
        const exists = prev.some((msg) => msg.id === aiMessage.id);
        if (exists) return prev;
        return [...prev, aiMessage];
      });

      const renderEndTime = performance.now();
      console.log(
        `[TIMING] State update: ${(renderEndTime - renderStartTime).toFixed(
          2
        )}ms`
      );
    } catch (error) {
      console.error("Error sending message:", error);
      const errorMessage: Message = {
        id: (Date.now() + 1).toString(),
        content:
          "Sorry, I'm having trouble connecting right now. Please try again in a moment.",
        sender: "ai",
        timestamp: new Date(),
      };
      setMessages((prev) => [...prev, errorMessage]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleKeyPress = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage();
    }
  };

  // Handle category click
  const handleCategoryClick = (category: string) => {
    setInputValue(category);
  };

  // Don't render until mounted to prevent hydration mismatch
  if (!mounted) {
    return null;
  }

  return (
    <div
      className={`flex flex-col relative overflow-hidden mobile-full-height ${
        isDark ? "dark" : ""
      }`}
      style={{ height: "calc(100vh - 20px)" }}
    >
      {/* Background Elements */}
      <div className="absolute  pointer-events-none" />

      {/* Header */}
      <motion.header
        initial={{ y: -20, opacity: 0 }}
        animate={{ y: 0, opacity: 1 }}
        transition={{ duration: 0.6, ease: "easeOut" }}
        className="bg-white/70 dark:bg-gray-800/70 backdrop-blur-xl border-b border-white/20 dark:border-gray-700/20 shadow-sm relative z-10"
      >
        <div className="container mx-auto px-4 py-2 sm:py-3 md:py-4 flex items-center justify-between">
          <div className="flex items-center space-x-2 sm:space-x-3">
            <img
              src={logoImageMain}
              alt="Beautiful Homes Logo"
              width="135"
              height="40"
              className="h-10 w-auto"
            />
          </div>
          <div className="flex items-center space-x-2 sm:space-x-4">
            {/* 2-Shot Backend Indicator */}
            <motion.div
              className="px-3 py-1.5 rounded-full text-xs font-medium bg-blue-500 text-white shadow-lg"
              whileHover={{ scale: 1.05 }}
              whileTap={{ scale: 0.95 }}
            >
              🚀 2-Shot RAG
            </motion.div>
            <DarkModeToggle isDark={isDark} onToggle={toggleTheme} />
            <motion.div
              className="hidden sm:flex items-center space-x-2 text-sm text-gray-500 dark:text-gray-400"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ delay: 0.3 }}
            >
              <motion.div
                className="w-2 h-2 bg-green-400 rounded-full shadow-sm"
                animate={{ scale: [1, 1.2, 1] }}
                transition={{ duration: 2, repeat: Infinity }}
              />
              <span className="font-medium">Online</span>
            </motion.div>
          </div>
        </div>
      </motion.header>

      {/* Chat Container */}
      <div className="container mx-auto px-4 sm:px-4 pt-2 sm:pt-4 pb-0 max-w-[1200px] min-w-[375px] flex-1 flex flex-col min-h-0">
        <div className="bg-white dark:bg-gray-900 flex-1 flex flex-col relative overflow-hidden border border-gray-200 dark:border-gray-700 rounded-lg min-h-0">
          {/* Chat container background */}
          <div className="absolute inset-0 bg-gradient-to-b from-white/20 via-white/10 to-white/5 dark:from-gray-800/20 dark:via-gray-800/10 dark:to-gray-800/5 pointer-events-none" />

          {/* Messages Area */}
          <div className="flex-1 overflow-y-auto p-2 sm:p-3 md:p-6 space-y-3 sm:space-y-4 md:space-y-6 relative min-h-0 flex flex-col">
            {/* Welcome Section */}
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              className="flex flex-col items-center justify-between pb-4 sm:pb-7"
            >
              <div className="flex flex-col items-start w-full">
                <img
                  src={logoImage}
                  alt="Beautiful Homes Logo"
                  width="60"
                  height="75"
                  className="sm:w-20 sm:h-25"
                />
                <h3 className="text-base sm:text-lg text-left font-semibold mb-2 text-gray-900 dark:text-gray-100 fade-up fade-up-delay-2 font-biorhyme">
                  Welcome to Beautiful Homes AI
                </h3>
                <p className="text-xs sm:text-sm text-left text-gray-600 dark:text-gray-300 fade-up fade-up-delay-3 font-biorhyme">
                  Powered by advanced 2-shot RAG technology for precise,
                  context-aware responses. Ask me about home decor, furniture,
                  materials, or get product recommendations!
                </p>
              </div>
            </motion.div>

            <AnimatePresence mode="wait">
              {messages.map((message) => (
                <ChatMessage
                  key={message.id}
                  message={message}
                  onCategoryClick={handleCategoryClick}
                  onProductSelect={handleProductSelection}
                  selectedProducts={selectedProducts}
                  onProductViewChange={handleProductViewChange}
                  onFollowUpClick={(question) => {
                    // Send follow-up question as a new message
                    setInputValue(question);
                    handleSendMessage();
                  }}
                />
              ))}
            </AnimatePresence>

            {isLoading && (
              <motion.div
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                transition={{ duration: 0.3 }}
                className="flex items-start space-x-3 w-full"
              >
                <motion.div
                  className="w-8 h-8 rounded-full flex items-center justify-center flex-shrink-0 shadow-lg"
                  animate={{ scale: [1, 1.1, 1] }}
                  transition={{ duration: 1.5, repeat: Infinity }}
                >
                  <div className="w-10 h-10 rounded-full p-2 flex items-center justify-center flex-shrink-0 shadow-lg">
                    <img
                      src={logoImageAP}
                      alt="Beautiful Homes Logo AP"
                      width="60"
                      height="75"
                      className="sm:w-20 sm:h-25"
                    />
                  </div>
                </motion.div>
                <div className="bg-white/80 dark:bg-gray-800/80 backdrop-blur-sm rounded-2xl px-4 py-3 shadow-lg border border-white/50 dark:border-gray-600/50 max-w-xs lg:max-w-md">
                  <TypingIndicator />
                </div>
              </motion.div>
            )}

            <div ref={messagesEndRef} />
          </div>

          {/* Input Area */}
          <motion.div
            className="p-2 sm:p-3 md:p-4 border-t border-white/30 dark:border-gray-600/30 bg-white/20 dark:bg-gray-800/20 backdrop-blur-sm relative flex-shrink-0 mobile-input-area"
            animate={{
              backgroundColor: isInputFocused
                ? isDark
                  ? "rgba(55, 65, 81, 0.4)"
                  : "rgba(255, 255, 255, 0.4)"
                : isDark
                ? "rgba(55, 65, 81, 0.2)"
                : "rgba(255, 255, 255, 0.2)",
            }}
            transition={{ duration: 0.3 }}
          >
            <div className="flex flex-col space-y-1">
              {/* Integrated Textarea with Button */}
              <div className="flex-1">
                <AnimatedTextarea
                  value={inputValue}
                  onChange={(e) => setInputValue(e.target.value)}
                  onKeyPress={handleKeyPress}
                  onFocus={() => setIsInputFocused(true)}
                  onBlur={() => setIsInputFocused(false)}
                  placeholder="✨ Ask me anything about home decor... What's your style, budget, and room preferences?"
                  placeholderMobile="✨ Ask about home decor..."
                  isLoading={isLoading}
                  disabled={isLoading}
                  onSend={handleSendMessage}
                  canSend={inputValue.trim().length > 0}
                />
              </div>

              {/* Help text - centered and compact */}
              <div className="text-center">
                <p className="text-xs text-gray-500 dark:text-gray-400 font-medium">
                  Press Enter to send, Shift+Enter for new line
                </p>
              </div>
            </div>
          </motion.div>
        </div>
      </div>
    </div>
  );
}

export default App;
